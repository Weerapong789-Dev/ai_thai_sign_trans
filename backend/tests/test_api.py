"""API tests: REST endpoints, the WebSocket protocol, origin checks and session cleanup."""

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app import config
from app import main as main_module
from app.main import app
from app.model import artifacts
from app.pipeline import V_JOINTS, predict_window
from app.session import InferenceSession

client = TestClient(app)


def blank_jpeg(width=320, height=240):
    ok, buf = cv2.imencode(".jpg", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return buf.tobytes()


def wait_for_no_sessions(timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if client.get("/health").json()["active_sessions"] == 0:
            return True
        time.sleep(0.05)
    return False


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["n_classes"] == len(artifacts.label_map)
    assert body["confidence_threshold"] == pytest.approx(config.CONFIDENCE_THRESHOLD)


def test_classes():
    label_map = client.get("/classes").json()["label_map"]
    assert len(label_map) == artifacts.n_classes


def test_ws_allowed_origin_returns_status_for_each_frame():
    origin = sorted(config.ALLOWED_ORIGINS)[0]
    with client.websocket_connect("/ws/infer", headers={"origin": origin}) as ws:
        ws.send_bytes(blank_jpeg())
        msg = ws.receive_json()
    assert msg["type"] == "status"
    assert msg["state"] == "idle"
    assert set(msg["landmarks"]) == {"pose", "left_hand", "right_hand"}


def test_ws_without_origin_is_allowed():
    with client.websocket_connect("/ws/infer") as ws:
        ws.send_bytes(blank_jpeg())
        assert ws.receive_json()["type"] == "status"


def test_ws_undecodable_frame_returns_error_and_session_continues():
    with client.websocket_connect("/ws/infer") as ws:
        ws.send_bytes(b"not an image")
        assert ws.receive_json() == {"type": "error", "message": "decode frame failed"}
        ws.send_bytes(blank_jpeg())
        assert ws.receive_json()["type"] == "status"


def test_ws_text_message_returns_error_and_session_continues():
    with client.websocket_connect("/ws/infer") as ws:
        ws.send_text("hello")
        assert ws.receive_json() == {"type": "error", "message": "expected a binary JPEG/PNG frame"}
        ws.send_bytes(blank_jpeg())
        assert ws.receive_json()["type"] == "status"


def test_ws_disallowed_origin_is_rejected():
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect("/ws/infer", headers={"origin": "https://evil.example.com"}):
            pass
    assert exc.value.code == 1008


def test_ws_server_busy_is_reported_with_close_code(monkeypatch):
    monkeypatch.setattr(config, "MAX_CONCURRENT_SESSIONS", 0)
    with client.websocket_connect("/ws/infer") as ws:
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1013


def test_ws_internal_error_closes_socket_and_frees_session(monkeypatch):
    def boom(self, frame, timestamp):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(main_module.InferenceSession, "process_frame", boom)
    with client.websocket_connect("/ws/infer") as ws:
        ws.send_bytes(blank_jpeg())
        with pytest.raises(WebSocketDisconnect) as exc:
            ws.receive_json()
    assert exc.value.code == 1011
    assert wait_for_no_sessions()


def test_predict_window_returns_probabilities():
    rng = np.random.default_rng(0)
    window = rng.normal(0.5, 0.05, size=(20, V_JOINTS, 4)).astype(np.float32)
    window[3:6, 40:60] = np.nan  # missing hand frames are interpolated
    probs = predict_window(window)
    assert probs.shape == (artifacts.n_classes,)
    assert probs.sum() == pytest.approx(1.0, abs=1e-5)


def test_completed_gesture_produces_prediction_message():
    session = InferenceSession()
    try:
        window = np.random.default_rng(1).normal(0.5, 0.05, size=(15, V_JOINTS, 4)).astype(np.float32)
        session._handle_gesture_complete(window)
        messages = session.process_frame(np.zeros((240, 320, 3), dtype=np.uint8), timestamp=0.0)
    finally:
        session.close()
    assert [m["type"] for m in messages] == ["prediction", "status"]
    prediction = messages[0]
    assert prediction["class_name"] in artifacts.label_map.values()
    assert 0.0 <= prediction["confidence"] <= 1.0
    assert prediction["is_confident"] == (prediction["confidence"] >= config.CONFIDENCE_THRESHOLD)
