"""Web demo: match a playlist to the catalogue, reorder it smoothly, suggest additions.

Run locally (after building the dpo_native module, see web/README.md):
    DPO_DATA=data/spotify_songs.csv uvicorn web.app:app --reload
"""

import csv
import io
import os
import re
import unicodedata
from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import dpo_native

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DPO_DATA", ROOT.parent / "data" / "spotify_songs.csv"))
MAX_TRACKS = 200
SAMPLE_PLAYLISTS = [
    "5CTzufLc0f6MufjKYrIaoO",  # EDM House & Dance
    "37i9dQZF1DXco4ODkIraMD",  # Reggaeton Rewind
    "4frhr6RQM2fMOm2mpvOVo6",  # ElectroPop 2020
    "6RLvj5OnEuPzI1P02KwnzK",  # New Jack City
    "37i9dQZF1DXde9tuMHuIsj",  # Trap Land
    "56dbowk1V5ycS5jW7DSvi5",  # Blues Rock
]
FLOW_FEATURES = ["energy", "valence", "danceability", "tempo"]


def normalise(text: str) -> str:
    """Lower-case title key: drops accents, bracketed parts and ' - Remastered' style suffixes."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = re.sub(r"[\(\[].*?[\)\]]", " ", text.lower())
    text = text.split(" - ")[0]
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def first_artist(text: str) -> str:
    return normalise(re.split(r",|;| feat\.? | & ", text)[0])


engine = dpo_native.Engine(str(DATA))
by_title: dict[tuple[str, str], int] = {}
for index, (track_id, name, artist) in enumerate(engine.titles()):
    key = (normalise(name), first_artist(artist))
    best = by_title.get(key)
    if best is None or engine.song(index)["popularity"] > engine.song(best)["popularity"]:
        by_title[key] = index

samples: "OrderedDict[str, dict]" = OrderedDict()
with open(DATA, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        pid = row["playlist_id"]
        if pid not in SAMPLE_PLAYLISTS:
            continue
        entry = samples.setdefault(pid, {"id": pid, "name": row["playlist_name"].strip(), "tracks": []})
        if row["track_id"] not in entry["tracks"]:
            entry["tracks"].append(row["track_id"])
samples = OrderedDict((pid, samples[pid]) for pid in SAMPLE_PLAYLISTS if pid in samples)


class Track(BaseModel):
    id: str | None = None
    name: str | None = None
    artist: str | None = None


class OptimiseRequest(BaseModel):
    tracks: list[Track] = Field(..., max_length=MAX_TRACKS)
    recommend: int = Field(10, ge=0, le=30)


class CsvRequest(BaseModel):
    text: str = Field(..., max_length=2_000_000)


def match(track: Track) -> int | None:
    if track.id:
        found = engine.find(track.id.split(":")[-1])
        if found is not None:
            return found
    if track.name and track.artist:
        return by_title.get((normalise(track.name), first_artist(track.artist)))
    return None


def describe(index: int) -> dict:
    song = engine.song(index)
    features = song["features"]
    return {
        "id": song["id"],
        "name": song["name"],
        "artist": song["artist"],
        **{f: round(features[f], 3) for f in FLOW_FEATURES},
    }


app = FastAPI(title="Dynamic Playlist Optimiser")


@app.get("/api/samples")
def list_samples() -> list[dict]:
    return [{"id": s["id"], "name": s["name"], "count": len(s["tracks"])} for s in samples.values()]


@app.get("/api/samples/{playlist_id}")
def get_sample(playlist_id: str) -> dict:
    if playlist_id not in samples:
        raise HTTPException(404, "unknown sample playlist")
    s = samples[playlist_id]
    return {"name": s["name"], "tracks": [{"id": t} for t in s["tracks"][:MAX_TRACKS]]}


@app.post("/api/parse-csv")
def parse_csv(request: CsvRequest) -> dict:
    """Reads a playlist export: Exportify-style columns, or any CSV with title and artist columns."""
    reader = csv.DictReader(io.StringIO(request.text))
    if not reader.fieldnames:
        raise HTTPException(400, "empty CSV")
    fields = {name.lower().strip(): name for name in reader.fieldnames}

    def column(*candidates: str) -> str | None:
        return next((fields[c] for c in candidates if c in fields), None)

    id_col = column("track uri", "spotify uri", "track id", "track_id", "uri", "id")
    name_col = column("track name", "track_name", "name", "title", "song")
    artist_col = column("artist name(s)", "artist name", "artist", "artists", "track_artist")
    if not id_col and not (name_col and artist_col):
        raise HTTPException(400, "need a track URI/ID column, or track name and artist columns")
    tracks = []
    for row in reader:
        tracks.append({
            "id": (row.get(id_col) or None) if id_col else None,
            "name": (row.get(name_col) or None) if name_col else None,
            "artist": (row.get(artist_col) or None) if artist_col else None,
        })
        if len(tracks) == MAX_TRACKS:
            break
    return {"tracks": tracks}


@app.post("/api/optimise")
def optimise(request: OptimiseRequest) -> dict:
    matched: list[int] = []
    unmatched: list[dict] = []
    seen: set[int] = set()
    for track in request.tracks:
        index = match(track)
        if index is None:
            unmatched.append(track.model_dump())
        elif index not in seen:
            seen.add(index)
            matched.append(index)
    if len(matched) < 2:
        raise HTTPException(422, "fewer than 2 songs matched the catalogue; nothing to reorder")

    result = engine.order(matched)
    original_cost = result["original_cost"]
    optimised_cost = result["optimised_cost"]
    recommendations = [
        {**describe(index), "score": round(score, 3)}
        for index, score in engine.recommend(matched, request.recommend)
    ] if request.recommend else []

    return {
        "submitted": len(request.tracks),
        "matched": len(matched),
        "unmatched": unmatched[:50],
        "original": [describe(i) for i in matched],
        "optimised": [describe(i) for i in result["order"]],
        "original_steps": [round(c, 4) for c in result["original_steps"]],
        "optimised_steps": [round(c, 4) for c in result["optimised_steps"]],
        "cost": {
            "original": round(original_cost, 4),
            "random": round(result["random_cost"], 4),
            "greedy": round(result["greedy_cost"], 4),
            "optimised": round(optimised_cost, 4),
        },
        "smoother_than_original_pct": round(100 * (1 - optimised_cost / original_cost), 1) if original_cost else 0.0,
        "smoother_than_random_pct": round(100 * (1 - optimised_cost / result["random_cost"]), 1),
        "recommendations": recommendations,
    }


@app.get("/api/health")
def health() -> dict:
    return {"songs": engine.size(), "samples": len(samples)}


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(ROOT / "static" / "index.html")
