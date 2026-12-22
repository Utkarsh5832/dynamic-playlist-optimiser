# Dynamic Playlist Optimiser

[![CI](https://github.com/Utkarsh5832/dynamic-playlist-optimiser/actions/workflows/ci.yml/badge.svg)](https://github.com/Utkarsh5832/dynamic-playlist-optimiser/actions/workflows/ci.yml)

A C++17 music recommendation engine that ranks ~28k Spotify tracks for a listener, updates rankings as they like or skip songs, and orders the final playlist for smooth transitions. A Python harness measures quality against baselines.

**Live demo: [dynamic-playlist-optimiser.onrender.com](https://dynamic-playlist-optimiser.onrender.com)**: pick a sample, upload a Spotify playlist CSV, or paste songs, and get a smoother order plus suggestions. Runs on the C++ core through pybind11 and FastAPI (`web/`). The free instance sleeps when idle, so the first load can take about a minute.

## Results

Final numbers on the held-out **test split** (219 playlists never used for any design or tuning decision), scored once with every setting frozen from validation. Timings from an Intel Core i7-13650HX, WSL2 Ubuntu, g++ 15.2 (Release).

| What | Result |
| --- | --- |
| Recommendation quality | NDCG@10 **0.178** vs 0.162 artist-only (+10%) and 0.002 popularity; Hit@10 **53.9%** vs 45.2% |
| Live feedback, cold start (1 seed) | completion **11.0% → 12.3%** over 20 songs, at **15.6 µs** p99 per reaction vs 3.85 ms for a full re-score (~250×) |
| Ranking data structure (benchmark, 28,356 songs) | indexed heap p99 **0.67 µs** per event vs 36.3 µs re-sorting (54×) at 10 updates per event |
| Playlist ordering | **55.9%** smoother transitions than a random order; 2-opt within **0.85%** of the exact optimum on 12-song subsets, 14.5 µs per playlist (p50) |

Test results are close to validation (NDCG 0.178 vs 0.175, ordering 55.9% vs 55.7%), so there is no sign that the tuned settings overfit the validation playlists. Files: `results/test_k10.csv`, `results/session_test.csv`, `results/order_test.csv`.

## Layout

```
include/dpo/, src/   C++ library: catalog, recommender, rankers, live session, ordering
src/main.cpp         dpo command-line tool (recommend, batch, session, order)
web/                 web demo: pybind11 bindings, FastAPI app, single-page UI
bench/               ranking benchmark and chart script
tests/               GoogleTest suite (78 tests)
eval/                Python evaluation harness and metric tests
results/             CSV outputs of the runs quoted in this README
```

## Build

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build            # unit tests (GoogleTest)
./build/dpo_bench                 # ranking data structure benchmark (CSV)
./build/dpo stats data/spotify_songs.csv
./build/dpo recommend data/spotify_songs.csv 5sICkBXVmaCQk5aISGR3x1 10
./build/dpo recommend data/spotify_songs.csv 5sICkBXVmaCQk5aISGR3x1 10 --neighbours 0 --artist-weight 0   # audio only
```

## Data

```bash
./scripts/download_data.sh
```

Downloads `spotify_songs.csv` (TidyTuesday, 21 Jan 2020) into `data/` and verifies its checksum.

## Evaluation

Each playlist with 20+ tracks acts as a user: 80% of its tracks are the seeds and 20% are held out. Playlists are split into validation (tuning) and test (reported once at the end) sets by a hash of the playlist id.

```bash
pip install -r requirements.txt
python eval/evaluate.py --split val
```

Validation results, k = 10, 219 users (`results/val_k10.csv`):

| Method | P@10 | R@10 | NDCG@10 | Hit@10 |
| --- | --- | --- | --- | --- |
| Random | 0.0000 | 0.0000 | 0.0000 | 0.000 |
| Popularity | 0.0059 | 0.0033 | 0.0055 | 0.023 |
| Artist only | 0.1461 | 0.1187 | 0.1609 | 0.489 |
| Content: mean profile | 0.0146 | 0.0100 | 0.0157 | 0.119 |
| Content: kNN over seeds | 0.0169 | 0.0121 | 0.0211 | 0.128 |
| Hybrid: mean profile + artist | 0.1434 | 0.1173 | 0.1682 | 0.466 |
| **Hybrid: kNN over seeds + artist** (default) | **0.1502** | **0.1236** | **0.1750** | **0.498** |

Test results, same settings, run once (`results/test_k10.csv`):

| Method | P@10 | R@10 | NDCG@10 | Hit@10 |
| --- | --- | --- | --- | --- |
| Random | 0.0005 | 0.0002 | 0.0004 | 0.005 |
| Popularity | 0.0018 | 0.0021 | 0.0016 | 0.014 |
| Artist only | 0.1443 | 0.1028 | 0.1620 | 0.452 |
| Content: mean profile | 0.0114 | 0.0069 | 0.0134 | 0.101 |
| Content: kNN over seeds | 0.0155 | 0.0096 | 0.0173 | 0.137 |
| Hybrid: mean profile + artist | 0.1502 | 0.1096 | 0.1730 | 0.534 |
| **Hybrid: kNN over seeds + artist** (default) | **0.1548** | **0.1134** | **0.1782** | **0.539** |

## Model

For seed songs S and a candidate song c:

```
score(c) = sim(c, S) + w * (fraction of S by c's artist)
sim(c, S) = mean of the m largest cosines between c and individual seeds
```

Features are min-max scaled (1st to 99th percentile) and centred on the catalog mean before cosine. Other versions of a song (same name and artist under a different `track_id`) are skipped. Defaults are m = 20 and w = 20, chosen on the validation split; NDCG is flat for w between 20 and 50.

Findings from the ablation:

- Audio features alone are a weak signal (NDCG 0.016). Comparing a candidate against each seed instead of one averaged profile raises it by a third, because a playlist often mixes several styles and their average describes none of them.
- Artist overlap is the strongest single signal. The hybrid improves on it by 9% NDCG, mainly by ordering a seed artist's songs by how close they sound to the playlist, and by filling the list sensibly once those run out.
- Blending in popularity lowered NDCG at every weight tried (0.05 to 0.3), so it is not used.

## Live ranking

During a session each like or skip changes some scores, and the top of the list must stay correct. `dpo::Ranker` has four implementations behind one interface, all tested against a brute-force sort under random updates:

| Ranker | update | top(k) |
| --- | --- | --- |
| Re-sort | O(1) | O(n log k) |
| `std::set` (erase + reinsert) | O(log n) | O(k) |
| Splay tree (erase + reinsert) | O(log n) amortised | O(k) amortised |
| Indexed max-heap | O(log n) | O(k log k) |

A splay tree is a BST keyed by score, so a score can't be edited while its node is in the tree. Writing the new score in place and splaying the node leaves the in-order walk unsorted, and `top(k)` returns the wrong songs: `SplayRanker(true)` keeps that variant, and `SplayRanker.InPlaceKeyEditBreaksOrdering` shows the failure. The default `SplayRanker` erases, rewrites and re-inserts.

`./build/dpo_bench`: n = 28,356 items, 2,000 events, each event applies u score updates then reads the top 10. Every event is timed after an untimed warm-up pass, over 3 passes (`results/bench.csv`). p50 / p99 µs per event:

| updates per event | re-sort | std::set | splay | indexed heap |
| --- | --- | --- | --- | --- |
| 1 | 22.66 / 39.87 | 0.42 / 0.65 | 0.69 / 0.98 | **0.24 / 0.31** |
| 10 | 22.05 / 36.27 | 2.75 / 3.30 | 6.00 / 7.08 | **0.49 / 0.67** |
| 100 | 23.41 / 47.90 | 27.90 / 43.40 | 59.45 / 107.50 | **3.14 / 7.38** |
| 1000 | **25.05 / 38.76** | 278.61 / 542.67 | 590.69 / 1032.23 | 28.17 / 55.69 |

![p99 latency per event against updates per event](results/bench_p99.png)

```bash
./build/dpo_bench > results/bench.csv
python bench/plot_bench.py results/bench.csv results/bench_p99.png
```

- The heap's p99 is 54× lower than re-sorting at 10 updates per event, and it stays ahead up to a few hundred updates. It lives in one contiguous array, so a sift touches cache-resident slots instead of chasing pointers.
- The splay tree is about 2× slower than `std::set` and 3–21× slower than the heap at p50. Every access rotates the whole path to the root, which only pays off when the same few keys are accessed repeatedly; live updates hit songs spread across the catalogue.
- When most scores change at once, a linear re-sort is as fast with a lower tail, so a full rebuild is the better choice there.

## Listening sessions

`eval/simulate.py` replays each validation playlist as a listener. A session starts from 1, 2 or 5 seed songs drawn from the playlist and plays 20 recommendations one at a time. A song counts as completed if its title is in the playlist and as skipped otherwise, and the engine sees each reaction before choosing the next song (`dpo session`, built on the indexed heap):

- **Like:** the artist bonus is re-weighted exactly as if the liked song were a seed, and its 500 nearest neighbours by audio are lifted by 0.5 × similarity. That is about 500 heap updates instead of re-scoring all songs.
- **Skip:** the song is removed. Also lowering its neighbours hurt (1 seed: 14.6% → 12.8% at weight 0.2, 12.5% at 0.5), because a song missing from a playlist is weak evidence of dislike.

```bash
python eval/simulate.py --split val
```

Completion rate over 20 songs, 219 validation sessions (`results/session_val.csv`). Latency is per reaction (update + next pick), with neighbour lists cached:

| Seeds | Popularity | No feedback | Artist re-weighting | **+ neighbour lift** | Full re-score |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.8% | 13.0% | 14.3% | **14.6%** | 14.7% |
| 2 | 1.7% | 16.1% | 17.3% | **18.0%** | 18.2% |
| 5 | 1.7% | 22.7% | 23.2% | **22.8%** | 23.7% |
| p99 latency (1 seed) | | 1.4 µs | 1.6 µs | **15 µs** | 3.7 ms |

On the test split (`results/session_test.csv`):

| Seeds | Popularity | No feedback | Artist re-weighting | **+ neighbour lift** | Full re-score |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.2% | 11.0% | 12.0% | **12.3%** | 12.4% |
| 2 | 1.2% | 14.5% | 15.4% | **15.1%** | 15.1% |
| 5 | 1.2% | 21.4% | 22.1% | **21.6%** | 22.2% |
| p99 latency (1 seed) | | 0.9 µs | 1.3 µs | **15.6 µs** | 3.85 ms |

Feedback matters most when little is known about the listener: with 1 or 2 seeds it lifts completion by 12%, and the incremental update recovers about 90% of the gain of full re-scoring at about 250× lower p99 latency. With 5 seeds the static list is already good, and feedback adds little. On the test split the neighbour lift helps with 1 seed but is slightly behind artist re-weighting alone with 2 and 5 seeds, so its benefit beyond the artist update is small and mostly a cold-start effect.

## Playlist ordering

The same songs can flow smoothly or jump between moods. The transition cost between two songs is the Euclidean distance between their normalised danceability, energy, valence, acousticness, tempo and loudness, and an order's cost is the sum over consecutive songs. Finding the cheapest order is the open-path travelling salesman problem, so `dpo order` uses heuristics (`include/dpo/ordering.hpp`):

- **Greedy nearest-neighbour** from every starting song, keeping the cheapest: O(m³) for m songs.
- **2-opt** on the greedy order: reverse any segment whose two boundary edges get cheaper, until no reversal helps. Each check is O(1), each sweep O(m²).
- **Held-Karp** dynamic programming over subsets gives the exact optimum for up to 16 songs, O(2ᵐ·m²), used only to measure the heuristics.
- The random baseline is exact rather than sampled: in a uniformly random order each step is a uniformly random pair, so the expected cost is (m − 1) × the mean pairwise cost.

```bash
python eval/order.py --split val --out results/order_val.csv
```

219 validation playlists (mean 71 songs), and a random 12-song subset of each solved exactly:

| | Full playlists | 12-song subsets |
| --- | --- | --- |
| Cost per step: random order | 0.618 | 0.621 |
| Cost per step: greedy | 0.286 | 0.397 |
| Cost per step: **greedy + 2-opt** | **0.274** | **0.388** |
| Smoother than random | **55.7%** | 37.6% |
| Gap to the exact optimum: greedy / 2-opt | – | 3.1% / **0.9%** |
| 2-opt time per playlist, p50 / p99 | 12.7 / 43.1 µs | 0.44 / 1.9 µs |
| Greedy (all starts) time per playlist, p50 | 745 µs | 5.6 µs |

On the test split (219 playlists, mean 74 songs, `results/order_test.csv`): 2-opt order is 55.9% smoother than random (greedy 53.9%), within 0.85% of optimal on 12-song subsets (greedy 3.0%), at 14.5 / 40.6 µs per playlist (p50 / p99).

2-opt removes another 4.2% of the greedy order's cost on full playlists and lands within 0.9% of optimal where the optimum can be computed, at tens of microseconds per playlist.

All timings in this README were measured on an Intel Core i7-13650HX, WSL2 Ubuntu, g++ 15.2 (Release build), and vary by a few µs between runs. Quality metrics are deterministic.
