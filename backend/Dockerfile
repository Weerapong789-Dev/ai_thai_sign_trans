FROM python:3.11-slim

# libgl1 and libglib2.0-0 are needed by mediapipe and opencv, even the headless build.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only torch (~200 MB instead of 800 MB+ for the CUDA build): the model has ~55k parameters and
# needs no GPU. Pinned to the version the image was tested with.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.15.0

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY models ./models

ENV MODELS_DIR=/app/models
EXPOSE 8000

# --workers 1: each WebSocket session keeps its own MediaPipe Holistic instance in memory, and the
# MAX_CONCURRENT_SESSIONS limit is counted per process. To serve more users, run more containers
# (scale horizontally) instead of adding workers (see README.md).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
