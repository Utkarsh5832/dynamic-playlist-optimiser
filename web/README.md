# Web demo

FastAPI app over the C++ core (`dpo_native`, built with pybind11 from `web/bindings.cpp`).

| Endpoint | Purpose |
| --- | --- |
| `GET /api/samples`, `GET /api/samples/{id}` | sample playlists from the dataset |
| `POST /api/parse-csv` | reads a playlist export (track URI, or track name + artist columns) |
| `POST /api/optimise` | matches tracks to the catalogue, reorders them (greedy + 2-opt), suggests additions |
| `GET /api/health` | catalogue and sample counts |

Tracks are matched by Spotify track ID first, then by normalised title and first artist.

## Run locally

```bash
pip install -r web/requirements.txt
cmake -S . -B build-py -DDPO_BUILD_PYTHON=ON -DDPO_BUILD_TESTS=OFF -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build-py --target dpo_native
PYTHONPATH=build-py uvicorn web.app:app --reload     # http://localhost:8000
```

## Docker

```bash
docker build -t dpo-web .
docker run -p 8000:8000 dpo-web
```

`render.yaml` deploys the same image as a free Render web service.
