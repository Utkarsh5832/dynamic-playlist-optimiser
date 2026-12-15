"""Offline evaluation: each playlist acts as a user.

For every playlist with at least MIN_TRACKS unique tracks, a seeded 80% of its
tracks are given to the recommender and the remaining 20% are held out. A
method scores well when its top-k recommendations contain held-out tracks.

Playlists are split into a validation set (for tuning) and a test set
(reported once) by a stable hash of the playlist id.
"""

import argparse
import hashlib
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

from metrics import hit_at_k, ndcg_at_k, precision_at_k, recall_at_k

ROOT = Path(__file__).resolve().parent.parent
MIN_TRACKS = 20
HOLDOUT_FRACTION = 0.2


def split_of(playlist_id: str) -> str:
    digest = hashlib.md5(playlist_id.encode()).hexdigest()
    return "val" if int(digest, 16) % 2 == 0 else "test"


def build_queries(df: pd.DataFrame, seed: int) -> list[dict]:
    queries = []
    for playlist_id, group in df.groupby("playlist_id", sort=True):
        tracks = sorted(group["track_id"].unique())
        if len(tracks) < MIN_TRACKS:
            continue
        rng = random.Random(f"{seed}:{playlist_id}")
        rng.shuffle(tracks)
        n_holdout = max(1, round(len(tracks) * HOLDOUT_FRACTION))
        queries.append({
            "playlist_id": playlist_id,
            "split": split_of(playlist_id),
            "seeds": tracks[n_holdout:],
            "holdout": set(tracks[:n_holdout]),
        })
    return queries


def run_model(binary: Path, data: Path, queries: list[dict], k: int, options: list[str]) -> dict[str, list[str]]:
    stdin = "".join(f"{q['playlist_id']}\t{','.join(q['seeds'])}\n" for q in queries)
    out = subprocess.run([str(binary), "batch", str(data), str(k), *options], input=stdin,
                         capture_output=True, text=True, check=True).stdout
    recs = {}
    for line in out.splitlines():
        qid, _, ids = line.partition("\t")
        recs[qid] = ids.split(",") if ids else []
    return recs


def run_popularity(tracks: pd.DataFrame, queries: list[dict], k: int) -> dict[str, list[str]]:
    ranked = tracks.sort_values(["track_popularity", "track_id"], ascending=[False, True])["track_id"].tolist()
    recs = {}
    for q in queries:
        seeds = set(q["seeds"])
        recs[q["playlist_id"]] = [t for t in ranked[: k + len(seeds)] if t not in seeds][:k]
    return recs


def run_artist(tracks: pd.DataFrame, queries: list[dict], k: int) -> dict[str, list[str]]:
    """Songs by the seeds' artists, most frequent artist first, popularity as tie-break.

    Skips seeds and repeated versions (same name and artist) like the hybrid model.
    """
    ranked = tracks.sort_values(["track_popularity", "track_id"], ascending=[False, True])
    by_artist = {artist: group for artist, group in ranked.groupby("track_artist", sort=False)}
    artist_of = dict(zip(tracks["track_id"], tracks["track_artist"]))
    title_of = dict(zip(tracks["track_id"], zip(tracks["track_name"], tracks["track_artist"])))
    popular = ranked["track_id"].tolist()
    recs = {}
    for q in queries:
        counts = pd.Series([artist_of[t] for t in q["seeds"]]).value_counts()
        # Stable order: share desc, then the artist's top popularity via `ranked` order.
        candidates = [t for artist in counts.index for t in by_artist[artist]["track_id"]]
        candidates.sort(key=lambda t: -counts[artist_of[t]])  # sort is stable
        seen = {title_of[t] for t in q["seeds"]}
        picks = []
        for t in candidates + popular:
            if len(picks) == k:
                break
            if title_of[t] in seen:
                continue
            seen.add(title_of[t])
            picks.append(t)
        recs[q["playlist_id"]] = picks
    return recs


def run_random(tracks: pd.DataFrame, queries: list[dict], k: int, seed: int) -> dict[str, list[str]]:
    all_ids = tracks["track_id"].tolist()
    recs = {}
    for q in queries:
        rng = random.Random(f"random:{seed}:{q['playlist_id']}")
        seeds = set(q["seeds"])
        picks = []
        while len(picks) < k:
            t = rng.choice(all_ids)
            if t not in seeds and t not in picks:
                picks.append(t)
        recs[q["playlist_id"]] = picks
    return recs


def score(queries: list[dict], recs: dict[str, list[str]], k: int) -> dict[str, float]:
    rows = []
    for q in queries:
        r = recs.get(q["playlist_id"], [])
        rows.append({
            f"P@{k}": precision_at_k(r, q["holdout"], k),
            f"R@{k}": recall_at_k(r, q["holdout"], k),
            f"NDCG@{k}": ndcg_at_k(r, q["holdout"], k),
            f"Hit@{k}": hit_at_k(r, q["holdout"], k),
        })
    return pd.DataFrame(rows).mean().to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "spotify_songs.csv")
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "dpo")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["val", "test", "all"], default="val")
    parser.add_argument("--out", type=Path, default=None, help="optional CSV path for the results table")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    tracks = df.drop_duplicates("track_id")
    queries = [q for q in build_queries(df, args.seed) if args.split == "all" or q["split"] == args.split]
    print(f"split={args.split}  users={len(queries)}  k={args.k}  seed={args.seed}", file=sys.stderr)

    def model(*options: str) -> dict[str, list[str]]:
        return run_model(args.binary, args.data, queries, args.k, list(options))

    methods = {
        "random": run_random(tracks, queries, args.k, args.seed),
        "popularity": run_popularity(tracks, queries, args.k),
        "artist only": run_artist(tracks, queries, args.k),
        "content: mean profile": model("--neighbours", "0", "--artist-weight", "0", "--no-dedupe"),
        "content: kNN seeds": model("--artist-weight", "0"),
        "hybrid: mean profile + artist": model("--neighbours", "0"),
        "hybrid: kNN seeds + artist": model(),
    }
    table = pd.DataFrame({name: score(queries, recs, args.k) for name, recs in methods.items()}).T
    print(table.round(4).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(args.out, index_label="method")
    return 0


if __name__ == "__main__":
    sys.exit(main())
