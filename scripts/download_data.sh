#!/usr/bin/env bash
set -euo pipefail

URL="https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-01-21/spotify_songs.csv"
OUT="data/spotify_songs.csv"
SHA256="9902920cfe4940f0914ebb6716801a42f7f19ac88fbd6693eaae7e2822b16845"

mkdir -p data
curl -fsSL "$URL" -o "$OUT"
echo "$SHA256  $OUT" | sha256sum -c -
