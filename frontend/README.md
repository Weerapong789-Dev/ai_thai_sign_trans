# Frontend

Static web UI for the Thai Sign Language recogniser. It opens the webcam, sends JPEG frames to the backend over
a WebSocket, draws the returned pose/hand skeleton, and shows each prediction with a confidence bar.
Plain HTML, CSS and JavaScript modules: no framework and no build step. The UI text is Thai, for its intended
users; all of it lives in `js/strings.js`.

```
frontend/
├── index.html
├── css/styles.css
├── js/
│   ├── config.js     backend URL, send rate, timeouts, JPEG quality (the only file you normally edit)
│   ├── strings.js    all user-facing text (Thai), in one place for translation
│   ├── api.js        WebSocket client + GET /health (confidence threshold)
│   ├── skeleton.js   draws MediaPipe pose/hand landmarks on the canvas
│   └── main.js       camera, send loop, start/stop lifecycle, UI state
├── templates/default.conf.template   nginx: serve the files + proxy /ws/infer, /health, /classes
└── Dockerfile                        nginx:alpine image used by docker-compose
```

## Run

**With Docker Compose** (from the repo root): `docker compose up --build`, then open <http://localhost:5173>.
nginx proxies the API to the backend, so `BACKEND_WS_URL` stays `""` (same origin).

**Without Docker:**

1. Start the backend on port 8000 (see `../backend/README.md`).
2. In `js/config.js`, set `BACKEND_WS_URL: "ws://localhost:8000/ws/infer"`.
3. Serve this folder and open <http://localhost:5173>:

   ```bash
   python3 -m http.server 5173
   ```

The backend allows `http://localhost:5173` by default. Serve from any other origin and you'll need to add it
to the backend's `ALLOWED_ORIGINS`.

Browsers only allow camera access on `https://` pages or `localhost`. The page must be served over HTTP,
because ES modules don't load from `file://`.

## How it behaves

- **One frame in flight:** a new frame is sent only after the server has answered the previous one (every frame
  gets exactly one `status` or `error` reply), at most every `SEND_INTERVAL_MS` (~11 fps). A slow server simply
  receives fewer frames instead of building up a delay.
- **Clean frames:** the frames sent to the server come from a hidden canvas, so the skeleton overlay drawn for
  the user is never part of the image MediaPipe analyses.
- **Failures stop cleanly:** if the camera can't be opened, the backend can't be reached within
  `CONNECT_TIMEOUT_MS`, or the connection closes (e.g. code 1013, server busy), the page releases the camera,
  stops sending and shows the reason.
- The confidence threshold marker comes from `GET /health` (falls back to `DEFAULT_CONFIDENCE_THRESHOLD` after
  `HEALTH_TIMEOUT_MS`).

## Protocol

| Direction | Message |
|---|---|
| browser → server | binary: one JPEG frame |
| server → browser | `{"type": "prediction", "class_name": "...", "confidence": 0.87, "is_confident": true}` when a sign ends (before that frame's status) |
| server → browser | `{"type": "status", "state": "idle" \| "recording", "landmarks": {...}}` once for every frame |
| server → browser | `{"type": "error", "message": "..."}` |
