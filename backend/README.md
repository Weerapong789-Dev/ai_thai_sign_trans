# Backend: Thai Sign Language Inference Server

FastAPI + WebSocket server. It receives raw video frames from a client (browser or app), runs MediaPipe
Holistic, gesture-boundary detection and the trained 1D-CNN on the server, and streams status and predictions
back in real time.

## Layout

```
backend/
├── app/
│   ├── main.py       FastAPI app: /health, /classes, WebSocket /ws/infer (origin check, session limit)
│   ├── config.py     all settings, read from environment variables / .env
│   ├── model.py      loads the CNN checkpoint, scaler and class mapping once at startup
│   ├── pipeline.py   keypoint extraction, normalisation and feature engineering (identical to training)
│   ├── gesture.py    time-based state machine that finds where each sign starts and ends
│   └── session.py    per-connection state: one MediaPipe instance + one state machine
├── models/           final_cnn_model.pth, final_cnn_scaler.pkl, class_mapping.json
├── scripts/
│   └── stream_video.py   streams a video file to the server like a webcam client (no camera needed)
├── tests/            pytest: test_gesture.py (state machine), test_api.py (REST, WebSocket, cleanup)
├── requirements.txt      runtime dependencies (used by the Dockerfile)
├── requirements-dev.txt  + pytest, httpx, websockets for tests and scripts
├── pytest.ini
├── Dockerfile
└── .env.example      template for .env
```

## Run locally

Python 3.10 (mediapipe 0.10.21 does not support 3.13).

```bash
cd backend
python3.10 -m venv .venv
./.venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu torch
./.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env                              # optional, see "Configuration"
./.venv/bin/pytest                                # 18 tests
./.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
curl http://localhost:8000/health
```

On Python 3.10, pip installs scikit-learn 1.7.x, while the scaler was saved with 1.9.0, so loading it prints an
`InconsistentVersionWarning`. It loads and predicts correctly; the Docker image (Python 3.11) uses 1.9.0 exactly.

### Stream a video file instead of a webcam

```bash
./.venv/bin/python scripts/stream_video.py "../ml/data/<class_name>/<video>.mp4" --fps 15
./.venv/bin/python scripts/stream_video.py clip.mp4 --origin http://localhost:5173   # test the origin allowlist
```

Dataset clips end exactly when the sign ends, with no pause afterwards, unlike real webcam use where the
signer's hands come to rest. That pause is what ends a gesture, so `stream_video.py` repeats the last frame
(`--hold-last-frame N`, default 20) to simulate it.

## Run with Docker

```bash
docker build -t sign-lang-inference .
docker run -p 8000:8000 --env-file .env sign-lang-inference
```

To run it together with the frontend, use `docker compose up --build` from the repository root.

## WebSocket protocol: `/ws/infer`

**Client → server:** one binary message per frame, the image encoded as JPEG or PNG
(in a browser: `canvas.toBlob(blob => ws.send(blob), "image/jpeg", 0.85)`). Text messages are answered with an
error and ignored.

**Server → client:** JSON text messages.

```jsonc
// when a gesture ends, before that frame's status
{"type": "prediction", "class_name": "โชคดี", "confidence": 0.879, "is_confident": true}
// exactly once for every processed frame; landmarks are normalised 0-1 (null = not detected)
{"type": "status", "state": "idle", "landmarks": {"pose": [[0.51, 0.32], ...], "left_hand": null, "right_hand": [[...]]}}
// a frame that could not be used; the session continues
{"type": "error", "message": "decode frame failed"}
```

Because every frame gets exactly one `status` (or `error`) reply, a client can wait for it before sending the
next frame. The bundled frontend does this, so a slow server receives fewer frames instead of a growing backlog.

**Close codes:** `1008` origin not allowed (the handshake is rejected; browsers usually report it as `1006`),
`1013` server busy (`MAX_CONCURRENT_SESSIONS` reached), `1011` internal error.

`class_name` is a Thai class label from `models/class_mapping.json`; the 26 labels are listed by `GET /classes`.

## Configuration

Copy `.env.example` to `.env`. `config.py` loads it automatically when run with uvicorn; with Docker pass
`--env-file .env`.

| Variable | Default | Meaning |
|---|---|---|
| `MODELS_DIR` | `backend/models` (`/app/models` in Docker) | folder with `final_cnn_model.pth`, `final_cnn_scaler.pkl`, `class_mapping.json` |
| `CONFIDENCE_THRESHOLD` | `0.70` | minimum probability for `is_confident`; also shown by the frontend (read from `/health`) |
| `VELOCITY_START_PER_SEC` | `1.2` | wrist speed (shoulder-widths/s) that starts a gesture |
| `VELOCITY_STOP_PER_SEC` | `0.6` | wrist speed below which the hands count as still |
| `STOP_PATIENCE_SEC` | `0.25` | how long the hands must stay still to end a gesture |
| `MIN_GESTURE_SEC` | `0.32` | a gesture is never ended earlier than this |
| `MAX_GESTURE_SEC` | `3.0` | a prediction is forced after this long |
| `MODEL_COMPLEXITY` | `1` | MediaPipe Holistic model: `1` matches training; `0` is ~13% faster but less accurate |
| `MAX_CONCURRENT_SESSIONS` | `8` | WebSocket sessions per process (each holds a MediaPipe instance) |
| `ALLOWED_ORIGINS` | `http://localhost:8000,http://127.0.0.1:8000,http://localhost:5173,http://127.0.0.1:5173` | comma-separated browser origins allowed to use the REST endpoints and `/ws/infer` |

The gesture settings are in seconds, so they behave the same at any client frame rate. At 30 fps the defaults
reproduce the values tuned in `ml/notebooks/webcam_inference.ipynb` (velocity 0.04 / 0.02 per frame; 8, 10 and
90 frames). The older frame-based variables (`VELOCITY_START_THRESHOLD`, `STOP_PATIENCE_FRAMES`, ...) are no
longer read; the server logs a warning if it finds them.

**Production:** set `ALLOWED_ORIGINS` to your real frontend origin(s), e.g. `ALLOWED_ORIGINS=https://your-domain`.
The default allows only localhost, so browsers on any other origin are refused.

## Deploy on AWS

[../docs/DEPLOYMENT.md](../docs/DEPLOYMENT.md) is a complete walkthrough of the single-instance setup (EC2 +
Docker + Caddy for TLS). Two general options:

### Option A: EC2 + Docker (simplest)

1. **Instance type:** no GPU needed (the model has ~55k parameters). A `t3.medium` (2 vCPU, 4 GB) is a
   reasonable start for a handful of concurrent users; each session keeps a MediaPipe instance in memory for
   the whole connection, so load-test before relying on a number.
2. Install Docker (Amazon Linux 2023: `sudo dnf install -y docker && sudo systemctl enable --now docker`).
3. Build the image on the instance, or push it to ECR from your machine:
   ```bash
   aws ecr create-repository --repository-name sign-lang-inference
   docker tag sign-lang-inference:latest <account-id>.dkr.ecr.<region>.amazonaws.com/sign-lang-inference:latest
   aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <account-id>.dkr.ecr.<region>.amazonaws.com
   docker push <account-id>.dkr.ecr.<region>.amazonaws.com/sign-lang-inference:latest
   ```
4. On the instance: `docker run -d --restart unless-stopped --env-file .env -p 127.0.0.1:8000:8000 <image>`
5. Put a TLS reverse proxy (Caddy or nginx) in front and open only ports 80/443 in the security group.
6. **WebSockets are long-lived.** If you use an ALB, raise its idle timeout from the default 60 s (e.g. 300+),
   or it will cut connections that pause for longer than that.

### Option B: ECS Fargate (managed scaling)

1. Push the image to ECR as in A.3.
2. Create a task definition for it (1 vCPU / 2 GB or more) with the environment variables above.
3. Create a service behind an Application Load Balancer. ALBs support WebSockets out of the box, but set the
   idle timeout as in A.6.
4. Health check path: `/health`.
5. Scale on CPU utilisation or active connections, based on what you measure.

## Limitations

- **No TLS in the app.** Run it behind a reverse proxy or ALB that terminates TLS. Browsers only allow camera
  access on HTTPS pages (or `localhost`).
- **The origin check is not authentication.** It stops other websites from using the API from a browser, but
  any non-browser client can connect, and there is no rate limiting. Fine for a demo; add authentication
  before exposing it widely.
- **Each session costs real CPU and RAM** (one MediaPipe instance per connection). Load-test, then tune
  `MAX_CONCURRENT_SESSIONS` and the instance size or task count.
- **Current model:** 90.1% ± 3.2% accuracy in 5-fold cross-validation (`ml/notebooks/model_training_evaluation.ipynb`,
  828 clips, 26 classes), measured on clips trimmed to one sign. Live accuracy through gesture segmentation can be
  lower. To ship a retrained model, copy `final_cnn_model.pth` and `final_cnn_scaler.pkl` from `ml/output/models/`
  and `class_mapping.json` from `ml/output/prepared/` into `backend/models/`, then rebuild the image.
