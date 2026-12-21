"""Measures how smoothly each playlist can be ordered.

The transition cost between two songs is the distance between their
normalised flow features (see include/dpo/ordering.hpp); a playlist's cost is
the sum over consecutive songs. For every playlist of the split this compares
the expected cost of a random order with greedy nearest-neighbour and with
greedy followed by 2-opt. A second run takes a random 12-song subset of each
playlist, small enough to solve exactly, and reports how far each heuristic
is from the optimum.
"""

import argparse
import random
import subprocess
import sys
from pathlib import Path

import pandas as pd

from evaluate import ROOT, build_queries

COLUMNS = ["playlist_id", "songs", "random", "greedy", "two_opt", "optimal", "greedy_us", "two_opt_us"]


def playlists(df: pd.DataFrame, split: str, seed: int, subset: int | None) -> str:
    lines = []
    for q in build_queries(df, seed):
        if split != "all" and q["split"] != split:
            continue
        tracks = sorted(set(q["seeds"]) | q["holdout"])
        if subset:
            tracks = random.Random(f"order:{seed}:{q['playlist_id']}").sample(tracks, subset)
        lines.append(f"{q['playlist_id']}\t{','.join(tracks)}\n")
    return "".join(lines)


def run(binary: Path, data: Path, stdin: str, exact: bool) -> pd.DataFrame:
    args = [str(binary), "order", str(data)] + (["--exact"] if exact else [])
    out = subprocess.run(args, input=stdin, capture_output=True, text=True, check=True).stdout
    rows = [line.split("\t") for line in out.splitlines()]
    table = pd.DataFrame(rows, columns=COLUMNS)
    for col in COLUMNS[1:]:
        table[col] = pd.to_numeric(table[col], errors="coerce")
    return table


def summarise(t: pd.DataFrame) -> dict[str, float]:
    steps = t["songs"] - 1
    out = {
        "playlists": len(t),
        "mean songs": t["songs"].mean(),
        "random cost/step": (t["random"] / steps).mean(),
        "greedy cost/step": (t["greedy"] / steps).mean(),
        "2-opt cost/step": (t["two_opt"] / steps).mean(),
        "greedy vs random %": 100 * (1 - t["greedy"] / t["random"]).mean(),
        "2-opt vs random %": 100 * (1 - t["two_opt"] / t["random"]).mean(),
        "2-opt vs greedy %": 100 * (1 - t["two_opt"] / t["greedy"]).mean(),
        "greedy p50 us": t["greedy_us"].quantile(0.5),
        "2-opt p50 us": t["two_opt_us"].quantile(0.5),
        "2-opt p99 us": t["two_opt_us"].quantile(0.99),
    }
    if t["optimal"].notna().all():
        out["greedy gap to optimal %"] = 100 * (t["greedy"] / t["optimal"] - 1).mean()
        out["2-opt gap to optimal %"] = 100 * (t["two_opt"] / t["optimal"] - 1).mean()
        out["2-opt optimal share %"] = 100 * ((t["two_opt"] - t["optimal"]).abs() < 1e-6).mean()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "spotify_songs.csv")
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "dpo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subset", type=int, default=12, help="songs per playlist for the exact comparison")
    parser.add_argument("--split", choices=["val", "test", "all"], default="val")
    parser.add_argument("--out", type=Path, default=None, help="optional CSV path for the summary")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    full = summarise(run(args.binary, args.data, playlists(df, args.split, args.seed, None), exact=False))
    small = summarise(run(args.binary, args.data, playlists(df, args.split, args.seed, args.subset), exact=True))
    table = pd.DataFrame({"full playlists": full, f"{args.subset}-song subsets": small})
    print(f"split={args.split}  seed={args.seed}", file=sys.stderr)
    print(table.round(3).to_string())
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        table.round(3).to_csv(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
