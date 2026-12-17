"""Runtime configuration, read from environment variables (or backend/.env when running outside Docker)."""

import logging
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

try:
    # Load backend/.env automatically when running directly with uvicorn. In Docker, pass the same file
    # with `docker run --env-file .env` instead; loading it twice is harmless.
    from dotenv import load_dotenv

    load_dotenv(BASE_DIR / ".env")
except ImportError:
    pass

logger = logging.getLogger("sign-lang-inference")

MODELS_DIR = Path(os.environ.get("MODELS_DIR", BASE_DIR / "models"))

CNN_MODEL_PATH = MODELS_DIR / "final_cnn_model.pth"
SCALER_PATH = MODELS_DIR / "final_cnn_scaler.pkl"
CLASS_MAPPING_PATH = MODELS_DIR / "class_mapping.json"

# ---- Prediction ----
# Minimum softmax probability for a prediction to be reported as confident.
CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.70"))

# ---- Gesture segmentation (see app/gesture.py) ----
# All values are in seconds or shoulder-widths per second, so behaviour does not depend on how many
# frames per second the client sends. At 30 fps the defaults reproduce the per-frame values tuned in
# ml/notebooks/webcam_inference.ipynb: velocity 0.04 / 0.02 per frame, and 8 / 10 / 90 frames for the
# stop patience / minimum / maximum gesture length.
VELOCITY_START_PER_SEC = float(os.environ.get("VELOCITY_START_PER_SEC", "1.2"))  # hands start moving
VELOCITY_STOP_PER_SEC = float(os.environ.get("VELOCITY_STOP_PER_SEC", "0.6"))  # hands count as still
STOP_PATIENCE_SEC = float(os.environ.get("STOP_PATIENCE_SEC", "0.25"))  # stillness needed to end a sign
MIN_GESTURE_SEC = float(os.environ.get("MIN_GESTURE_SEC", "0.32"))  # a sign is never ended earlier
MAX_GESTURE_SEC = float(os.environ.get("MAX_GESTURE_SEC", "3.0"))  # force a prediction after this long

_LEGACY_FRAME_BASED_VARS = (
    "VELOCITY_START_THRESHOLD", "VELOCITY_STOP_THRESHOLD",
    "MIN_RECORDING_FRAMES", "MAX_RECORDING_FRAMES", "STOP_PATIENCE_FRAMES",
)
for _name in _LEGACY_FRAME_BASED_VARS:
    if _name in os.environ:
        logger.warning(
            "%s is no longer used: gesture thresholds are now time-based "
            "(VELOCITY_START_PER_SEC, VELOCITY_STOP_PER_SEC, STOP_PATIENCE_SEC, MIN_GESTURE_SEC, "
            "MAX_GESTURE_SEC). See backend/README.md.", _name,
        )

# ---- MediaPipe ----
# 1 matches the setting used to extract the training data (ml/notebooks/feature_extraction_pipeline.ipynb).
# 0 is faster on small CPUs but gives the model slightly lower-quality keypoints than it was trained on.
MODEL_COMPLEXITY = int(os.environ.get("MODEL_COMPLEXITY", "1"))

# ---- Capacity ----
# Each WebSocket session holds its own MediaPipe Holistic instance (RAM + CPU), so cap them per process.
MAX_CONCURRENT_SESSIONS = int(os.environ.get("MAX_CONCURRENT_SESSIONS", "8"))

# ---- CORS / WebSocket origin allowlist ----
# Comma-separated origins allowed to call the REST endpoints and open /ws/infer. The defaults only cover
# local development: 8000 = the backend itself, 5173 = the frontend served on its own
# (`python -m http.server 5173`). In production set e.g. ALLOWED_ORIGINS=https://your-domain in .env.
ALLOWED_ORIGINS = {
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000,http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip()
}
