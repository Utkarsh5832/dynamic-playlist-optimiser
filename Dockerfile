# Web demo image: builds the C++ core as a Python module and serves web/app.py.
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ cmake make curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY web/requirements.txt web/requirements.txt
RUN pip install --no-cache-dir -r web/requirements.txt
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY bench bench
COPY web web
COPY scripts scripts
RUN ./scripts/download_data.sh
RUN cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDPO_BUILD_TESTS=OFF -DDPO_BUILD_PYTHON=ON \
        -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" \
    && cmake --build build -j --target dpo_native

FROM python:3.12-slim
WORKDIR /app
COPY web/requirements.txt web/requirements.txt
RUN pip install --no-cache-dir -r web/requirements.txt
COPY --from=build /src/build/dpo_native*.so /app/lib/
COPY --from=build /src/data/spotify_songs.csv /app/data/spotify_songs.csv
COPY web web
ENV PYTHONPATH=/app/lib:/app DPO_DATA=/app/data/spotify_songs.csv PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn web.app:app --host 0.0.0.0 --port ${PORT}"]
