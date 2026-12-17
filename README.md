# Thai Sign Language Recognition (Isolated Signs)

[![CI](https://github.com/Weerapong789-Dev/thai-sign-language-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/Weerapong789-Dev/thai-sign-language-recognition/actions/workflows/ci.yml)

Real-time recognition of **26 Thai Sign Language (TSL) signs** (greetings and basic conversation) from a
regular webcam. The pipeline extracts body, hand and face keypoints with **MediaPipe Holistic**, turns them
into compact motion features, and classifies each sign with a small **1D-CNN** (~55k parameters). A
**FastAPI + WebSocket** backend runs the full pipeline on the CPU, and a lightweight browser frontend streams
camera frames and shows predictions live.

> The web UI and the sign labels are in Thai, for the intended users; code, comments and docs are in English.

## UI preview

![Demo: the app recognising ขอบคุณ, โชคดี, สบายดี and เรียน in turn, each with a full confidence bar](docs/images/ui-demo.gif)

A 32-second recording of the running app (Docker Compose) recognising four signs in a row:
**ขอบคุณ** ("thank you", 100%) → **โชคดี** ("good luck", 99.7%) → **สบายดี** ("I'm fine", 99.6%) →
**เรียน** ("to study", 100%). Each sign goes through the same states:

1. **รอท่ามือ...** / **พร้อม** ("waiting for a sign" / "ready"): hands at rest.
2. **กำลังจับท่า...** ("capturing sign"): the hands start moving; the hand skeletons appear and frames are recorded.
3. The hands come to rest, the sign is classified, and the Thai label and confidence bar appear for 2 seconds.
4. Back to **รอท่ามือ...** for the next sign. The skeleton briefly disappears between signs because each one
   comes from a different recording.

- **Top bar**: WebSocket URL, **เริ่มกล้อง + เชื่อมต่อ** ("Start camera + connect"), **หยุด** ("Stop") and the
  connection state (green **เชื่อมต่อสำเร็จ**, "Connected").
- **Video**: the live webcam image with the skeleton the server detected: body in blue, left hand in green,
  right hand in orange. (In this demo the camera image is hidden for privacy; only the skeleton is shown.)
- **Status row**: frames per second sent to the server, and whether the app is ready (**พร้อม**) or capturing a
  sign (**กำลังจับท่า...**).
- **Result row**: the recognised Thai sign and its confidence. The tick on the bar is the server's threshold
  (70% by default). Above it the label is shown in white with a blue bar; below it the app shows
  **ลองอีกครั้ง** ("Try again") with a grey bar.

## Highlights

- **End to end**: data collection tool → feature extraction → augmentation → training and evaluation → real-time
  serving with Docker Compose.
- **Server-side inference**: the browser only sends JPEG frames; MediaPipe, gesture segmentation and the model
  all run on the backend, so the client stays thin.
- **Automatic gesture segmentation**: a hand-velocity state machine (`IDLE ↔ RECORDING`) detects where each sign
  starts and ends, so there's no fixed sliding window and no button to press. Its thresholds are in seconds, so it
  behaves the same at any camera frame rate.
- **Training and serving share one preprocessing pipeline** (aspect-ratio correction, NaN interpolation,
  shoulder-width normalisation, temporal resampling), which avoids train/serve skew.

## Results

Stratified 5-fold cross-validation on 828 clips across 26 classes (`ml/notebooks/model_training_evaluation.ipynb`):

| Model | Accuracy | Notes |
|---|---|---|
| **1D-CNN** (deployed) | **90.1% ± 3.2%** | 2 × Conv1d (48/96 ch) + global average pooling, 264-dim "compact" features |
| LightGBM | 84.4% ± 3.0% | mean/std/min/max/median of the same features over time |

The biggest gain came from **collecting more data** (162 → 828 clips took accuracy from 44% to 90%), not from
a more complex model. Attention and BiLSTM variants did not help at the smaller data size.

Accuracy is measured on clips already trimmed to a single sign. Live accuracy through the automatic
segmentation can be lower.

## Repository layout

```
├── backend/            FastAPI + WebSocket inference service (Docker, CPU-only)
│   ├── app/            main.py, config.py, model.py, pipeline.py, gesture.py, session.py
│   ├── models/         trained CNN checkpoint, feature scaler, class mapping
│   ├── scripts/        stream_video.py: stream a video file to the API (no camera needed)
│   └── tests/          pytest: gesture state machine, REST + WebSocket API, prediction path
├── frontend/           static web UI (vanilla JS modules, no build step), served by nginx
│   ├── js/             config.js, strings.js (UI text), api.js (WebSocket client), skeleton.js, main.js
│   └── templates/      nginx config: static files + proxy /ws/infer, /health, /classes
├── ml/                 offline training pipeline (Jupyter notebooks)
│   ├── notebooks/      data collection → feature extraction → preparation → training → webcam demo
│   ├── data/           raw videos (not included, see docs/DATA.md)
│   └── output/         features, prepared splits, trained models
├── deploy/Caddyfile    reverse proxy + auto-TLS for a single-server deployment
├── docs/               DEPLOYMENT.md (AWS EC2 guide), DATA.md (dataset notes)
└── docker-compose.yml
```

## System architecture

```mermaid
flowchart LR
  subgraph Offline["ml/notebooks (offline)"]
    NB["collect → extract features → prepare → train"]
  end

  subgraph Browser["Browser · frontend/"]
    CAM["Webcam (getUserMedia)"] --> CAP["Hidden capture canvas<br/>JPEG, ≤ 11 fps, 1 frame in flight"]
    UI["Display canvas<br/>video + skeleton + label + confidence bar"]
  end

  subgraph Proxy["nginx · :5173"]
    NG["Static files + proxy<br/>/ws/infer, /health, /classes"]
  end

  subgraph Backend["FastAPI backend · :8000"]
    WS["WebSocket /ws/infer<br/>origin check, session limit"]
    MP["MediaPipe Holistic<br/>pose, hand and face keypoints"]
    GSM["Gesture state machine<br/>IDLE ↔ RECORDING by wrist speed"]
    FE["Preprocessing<br/>264 features × 30 frames"]
    CLS["StandardScaler → 1D-CNN<br/>26-class softmax"]
    TH["Confidence threshold<br/>(default 0.70)"]
  end

  CAP -- "binary JPEG frames" --> NG --> WS --> MP --> GSM
  GSM -- "sign ended" --> FE --> CLS --> TH
  MP -. "status: state + landmarks (every frame)" .-> UI
  TH -. "prediction: Thai label + confidence" .-> UI
  NB -. "model, scaler, class mapping → backend/models/" .-> CLS
```

Dotted arrows are replies to the browser (they travel back through the same WebSocket and nginx) or
offline hand-offs. For each frame the backend replies with a `status` message, preceded by a `prediction`
when that frame ended a sign. The full message format is in [backend/README.md](backend/README.md).

- **`frontend/`**: static page with no build step. It captures the webcam, sends one JPEG at a time, draws
  the skeleton from the landmarks the server returns, and shows the predicted sign with a confidence bar
  marked at the server's threshold (read from `GET /health`). All UI text is in `js/strings.js`.
- **`backend/`**: FastAPI service doing all the heavy work on the CPU. Each WebSocket session has its own
  MediaPipe instance and gesture state machine. When the hands slow down after a sign, the recorded frames
  are preprocessed exactly as in training, scaled, and classified by the 1D-CNN.
- **`ml/`**: offline notebooks that record clips, extract keypoints, augment, train and evaluate the model,
  then export the three files the backend loads from `backend/models/`.
- **Routing**: Docker Compose runs nginx (port 5173) in front of the backend (port 8000), so the page and the
  API share one origin and no cross-origin requests are needed. In production Caddy plays this role with
  automatic HTTPS ([docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)).

## Quick start

### Everything with Docker Compose

```bash
docker compose up --build
```

- Frontend: <http://localhost:5173>. Click **เริ่มกล้อง + เชื่อมต่อ** ("Start camera + connect") and allow camera access.
- Backend health: <http://localhost:8000/health> (also proxied at <http://localhost:5173/health>).

### Backend only (local Python)

```bash
cd backend
python3.10 -m venv .venv
./.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
./.venv/bin/pip install -r requirements-dev.txt
./.venv/bin/pytest                                   # run the tests (18)
./.venv/bin/uvicorn app.main:app --port 8000         # start the API
```

### Frontend only (no Docker)

```bash
cd frontend
# set BACKEND_WS_URL: "ws://localhost:8000/ws/infer" in js/config.js, then:
python3 -m http.server 5173
```

Open <http://localhost:5173>. The backend already allows `http://localhost:5173` by default.

### Training notebooks

```bash
python3.10 -m venv .venv
./.venv/bin/pip install -r ml/requirements.txt
./.venv/bin/jupyter lab ml/notebooks
```

The notebooks and the backend need **separate virtual environments**, because `opencv-python` (GUI) and
`opencv-python-headless` conflict with each other. See [ml/README.md](ml/README.md) for the pipeline order and
how to ship a newly trained model to `backend/models/`.

## Configuration

| Where | What |
|---|---|
| `backend/.env` (copy from `backend/.env.example`) | confidence threshold, gesture timing (seconds), MediaPipe complexity, `MAX_CONCURRENT_SESSIONS`, `ALLOWED_ORIGINS` (see [backend/README.md](backend/README.md#configuration)) |
| `frontend/js/config.js` | backend WebSocket URL (empty = same origin), send rate, timeouts, JPEG quality |
| `frontend/js/strings.js` | all UI text (Thai) |
| `docker-compose.yml` | `BACKEND_URL` for the frontend's nginx proxy |

## Dataset

The raw videos are **not included**, because they show identifiable people and include third-party clips.
See [docs/DATA.md](docs/DATA.md) for the expected folder layout and how to record your own data.

## Deployment

[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) walks through a single-instance AWS EC2 deployment: the Docker
backend behind Caddy (auto-TLS), with Caddy also serving `frontend/` ([deploy/Caddyfile](deploy/Caddyfile)).

## Tech stack

Python 3.10 (local) / 3.11 (Docker), MediaPipe Holistic, OpenCV, NumPy/Pandas/SciPy, PyTorch, LightGBM, scikit-learn, FastAPI,
WebSockets, pytest, vanilla JavaScript (ES modules), nginx, Docker Compose, Caddy, AWS EC2.

## Security note

The CNN checkpoint is loaded with `torch.load(weights_only=True)`, which cannot run code. The feature scaler
(`final_cnn_scaler.pkl`) is a joblib pickle, which can: only use model files from sources you trust.

## License

Code is released under the [MIT License](LICENSE). See [docs/DATA.md](docs/DATA.md) for notes on data and
trained weights.
