"""FastAPI inference server.

Receives raw video frames over a WebSocket, runs MediaPipe + gesture-boundary detection + the model on the
server, and streams status and predictions back in real time.

Run locally: uvicorn app.main:app --reload --port 8000
"""

import asyncio
import logging
import time

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .model import artifacts
from .session import InferenceSession

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sign-lang-inference")

app = FastAPI(title="Thai Sign Language Inference API")

# Restrict the REST endpoints (/health, /classes) to the frontend's origins (see ALLOWED_ORIGINS in
# app/config.py). CORSMiddleware does not cover the WebSocket handshake, so ws_infer() checks the Origin
# header itself.
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(config.ALLOWED_ORIGINS),
    allow_methods=["*"],
    allow_headers=["*"],
)

_active_sessions = 0
_sessions_lock = asyncio.Lock()

# WebSocket close codes (RFC 6455)
WS_POLICY_VIOLATION = 1008
WS_INTERNAL_ERROR = 1011
WS_TRY_AGAIN_LATER = 1013


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "device": str(artifacts.device),
        "n_classes": artifacts.n_classes,
        "feature_set": artifacts.feature_set,
        "active_sessions": _active_sessions,
        "confidence_threshold": config.CONFIDENCE_THRESHOLD,  # the frontend draws this on the confidence bar
    }


@app.get("/classes")
async def classes():
    return {"label_map": artifacts.label_map}


def _decode_frame(data: bytes):
    """Encoded image bytes (JPEG/PNG) from the client -> BGR numpy image, or None if it can't be decoded."""
    arr = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


@app.websocket("/ws/infer")
async def ws_infer(websocket: WebSocket):
    """Real-time inference over a WebSocket.

    Client -> server: one binary message per frame, the image encoded as JPEG or PNG
        (e.g. canvas.toBlob() in a browser). Text messages are answered with an error and ignored.
    Server -> client: JSON text messages
        {"type": "prediction", "class_name": "...", "confidence": 0.87, "is_confident": true}
            when a gesture ends (sent before that frame's status)
        {"type": "status", "state": "idle" | "recording",
         "landmarks": {"pose": [[x, y], ...] | null, "left_hand": ... , "right_hand": ...}}
            exactly once for every frame that was processed
        {"type": "error", "message": "..."}
            for a frame that could not be used; the session continues
    Close codes: 1008 origin not allowed (handshake rejected), 1013 server busy, 1011 internal error.
    """
    global _active_sessions

    # Browsers always send Origin for WebSockets, so a disallowed one is rejected. Non-browser clients
    # (scripts/stream_video.py, mobile apps) usually send none and are let through: this is a browser
    # safeguard, not authentication.
    origin = websocket.headers.get("origin")
    if origin is not None and origin not in config.ALLOWED_ORIGINS:
        logger.warning("rejected websocket connection from disallowed origin: %s", origin)
        await websocket.close(code=WS_POLICY_VIOLATION, reason="Origin not allowed")
        return

    async with _sessions_lock:
        server_busy = _active_sessions >= config.MAX_CONCURRENT_SESSIONS
        if not server_busy:
            _active_sessions += 1
    if server_busy:
        # Accept first so the client actually receives the close code and reason.
        await websocket.accept()
        await websocket.close(code=WS_TRY_AGAIN_LATER, reason="Server busy, too many concurrent sessions")
        return

    session = None
    try:
        await websocket.accept()
        loop = asyncio.get_running_loop()
        # MediaPipe, the gesture state machine and the model are blocking CPU work: run them in the thread
        # pool so other connections are not stalled. One session's frames are still processed in order.
        session = await loop.run_in_executor(None, InferenceSession)
        logger.info("client connected (active sessions: %d)", _active_sessions)

        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                logger.info("client disconnected")
                break
            data = message.get("bytes")
            if data is None:
                await websocket.send_json({"type": "error", "message": "expected a binary JPEG/PNG frame"})
                continue

            received_at = time.monotonic()
            frame = await loop.run_in_executor(None, _decode_frame, data)
            if frame is None:
                await websocket.send_json({"type": "error", "message": "decode frame failed"})
                continue

            for out in await loop.run_in_executor(None, session.process_frame, frame, received_at):
                await websocket.send_json(out)

    except WebSocketDisconnect:
        logger.info("client disconnected")
    except Exception:
        logger.exception("error in websocket session")
        try:
            await websocket.close(code=WS_INTERNAL_ERROR, reason="Internal server error")
        except Exception:  # the connection may already be gone
            pass
    finally:
        if session is not None:
            session.close()
        async with _sessions_lock:
            _active_sessions -= 1
