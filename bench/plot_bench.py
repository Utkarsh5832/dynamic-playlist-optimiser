"""Plot ranker latency against updates per event from dpo_bench CSV output.

Usage:
    ./build/dpo_bench > results/bench.csv
    python bench/plot_bench.py results/bench.csv results/bench_p99.png
"""

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

# Fixed colour per ranker, so a ranker keeps its colour across charts.
COLOURS = {
    "indexed heap": "#257de0",
    "re-sort": "#f47230",
    "std::set": "#00b894",
    "splay": "#6a4ce2",
}
ORDER = ["indexed heap", "re-sort", "std::set", "splay"]


def main(csv_path: str, png_path: str, metric: str = "p99_us") -> None:
    df = pd.read_csv(csv_path)
    n = int(df["n"].iloc[0])

    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=150)
    for name in ORDER:
        rows = df[df["ranker"] == name].sort_values("updates_per_event")
        if rows.empty:
            continue
        x, y = rows["updates_per_event"], rows[metric]
        ax.plot(x, y, color=COLOURS[name], linewidth=2, marker="o",
                markersize=5, label=name)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("score updates per event (log scale)")
    label = metric.replace("_us", "")
    ax.set_ylabel(f"{label} latency per event, µs (log scale)")
    ax.set_title(f"Ranking latency at n = {n:,} songs (lower is better)",
                 fontsize=11, loc="left")
    ax.grid(True, which="major", color="#e5e5e5", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color("#999999")
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(colors="#666666")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ticks = sorted(df["updates_per_event"].unique())
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))

    fig.tight_layout()
    fig.savefig(png_path)
    print(f"wrote {png_path}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: plot_bench.py <bench.csv> <out.png> [p99_us|p50_us|mean_us]")
    main(*sys.argv[1:4])
