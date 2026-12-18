"""Replays listening sessions: each playlist acts as a listener.

A session starts from a few seed songs drawn from the playlist and plays
`length` recommendations one at a time. A song counts as completed (liked)
if its title is in the playlist, otherwise as skipped; the reaction is fed
back to the engine before the next pick. Reports the completion rate.
"""

import argparse
import random
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from evaluate import ROOT, build_queries

CONFIGS = {
    "static (no feedback)": ["--no-feedback"],
    "feedback: artist re-weighting": ["--like-weight", "0"],
    "feedback: artist + neighbour lift": [],
    "feedback: full re-score": ["--rebuild"],
}


def make_sessions(df: pd.DataFrame, split: str, n_seeds: int, seed: int) -> str:
    lines = []
    for q in build_queries(df, seed):
        if split != "all" and q["split"] != split:
            continue
        playlist = sorted(set(q["seeds"]) | q["holdout"])
        rng = random.Random(f"session:{seed}:{q['playlist_id']}")
        lines.append(f"{q['playlist_id']}\t{','.join(rng.sample(playlist, n_seeds))}\t{','.join(playlist)}\n")
    return "".join(lines)


def run(binary: Path, data: Path, sessions: str, length: int, options: list[str]) -> dict[str, float]:
    proc = subprocess.run([str(binary), "session", str(data), str(length), "--warm", *options],
                          input=sessions, capture_output=True, text=True, check=True)
    stats = dict(re.findall(r"(completion|p50|p99) ([\d.]+)", proc.stderr))
    return {"completion": float(stats["completion"]), "p50_us": float(stats["p50"]), "p99_us": float(stats["p99"])}


def popularity(tracks: pd.DataFrame, sessions: str, length: int) -> float:
    ranked = tracks.sort_values(["track_popularity", "track_id"], ascending=[False, True])
    title = dict(zip(tracks["track_id"], zip(tracks["track_name"], tracks["track_artist"])))
    order = ranked["track_id"].tolist()
    hits = total = 0
    for line in sessions.splitlines():
        _, seeds, liked = line.split("\t")
        seen = {title[t] for t in seeds.split(",")}
        liked_titles = {title[t] for t in liked.split(",")}
        played = 0
        for t in order:
            if played == length:
                break
            if title[t] in seen:
                continue
            seen.add(title[t])
            hits += title[t] in liked_titles
            played += 1
        total += played
    return hits / total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "spotify_songs.csv")
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "dpo")
    parser.add_argument("--length", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 5])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split", choices=["val", "test", "all"], default="val")
    parser.add_argument("--out", type=Path, default=None, help="optional CSV path for the results table")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    tracks = df.drop_duplicates("track_id")
    rows = []
    for n_seeds in args.seeds:
        sessions = make_sessions(df, args.split, n_seeds, args.seed)
        print(f"split={args.split}  sessions={sessions.count(chr(10))}  seeds={n_seeds}  length={args.length}",
              file=sys.stderr)
        rows.append({"seeds": n_seeds, "method": "popularity", "completion": popularity(tracks, sessions, args.length)})
        for name, options in CONFIGS.items():
            rows.append({"seeds": n_seeds, "method": name, **run(args.binary, args.data, sessions, args.length, options)})
    table = pd.DataFrame(rows)
    print(table.round(4).to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.round(4).to_csv(args.out, index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
