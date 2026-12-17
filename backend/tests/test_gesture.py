"""Unit tests for the time-based gesture state machine (app/gesture.py)."""

import numpy as np
import pytest

from app import config
from app.gesture import STATE_IDLE, STATE_RECORDING, GestureStateMachine
from app.pipeline import LEFT_HAND_START, POSE_LEFT_SHOULDER, POSE_RIGHT_SHOULDER, V_JOINTS

SHOULDER_WIDTH = 0.2


def make_frame(left_wrist_x=0.5):
    """One raw keypoint frame: shoulders 0.2 apart, left wrist at the given x."""
    kp = np.zeros((V_JOINTS, 4), dtype=np.float32)
    kp[:, 3] = 1.0
    kp[POSE_LEFT_SHOULDER, :3] = (0.4, 0.5, 0.0)
    kp[POSE_RIGHT_SHOULDER, :3] = (0.6, 0.5, 0.0)
    kp[LEFT_HAND_START, :3] = (left_wrist_x, 0.7, 0.0)
    return kp


def gesture_frames(fps, move_sec=0.4, hold_sec=0.6, speed=3.0):
    """Hands still, then moving at `speed` shoulder-widths/s for move_sec, then still for hold_sec."""
    dt = 1.0 / fps
    frames, t, x = [], 0.0, 0.5
    for _ in range(3):  # a few still frames first
        frames.append((make_frame(x), t)); t += dt
    for _ in range(round(move_sec * fps)):
        x += speed * SHOULDER_WIDTH * dt
        frames.append((make_frame(x), t)); t += dt
    for _ in range(round(hold_sec * fps)):
        frames.append((make_frame(x), t)); t += dt
    return frames


def run(frames):
    completed = []
    gsm = GestureStateMachine(completed.append)
    states = [gsm.step(kp, t)[0] for kp, t in frames]
    return states, completed


def test_still_hands_stay_idle():
    states, completed = run([(make_frame(), i / 30) for i in range(30)])
    assert set(states) == {STATE_IDLE}
    assert completed == []


@pytest.mark.parametrize("fps", [30, 11, 5])
def test_move_then_hold_emits_one_gesture_at_any_frame_rate(fps):
    states, completed = run(gesture_frames(fps))
    assert STATE_RECORDING in states
    assert states[-1] == STATE_IDLE
    assert len(completed) == 1
    window = completed[0]
    assert window.shape[1:] == (V_JOINTS, 4)
    # The recorded gesture lasts about move_sec + stop patience, whatever the frame rate.
    duration = window.shape[0] / fps
    assert 0.4 <= duration <= 0.4 + config.STOP_PATIENCE_SEC + 2 / fps


def test_matches_notebook_frame_counts_at_30_fps():
    """At 30 fps the defaults reproduce the tuned per-frame settings: 8 still frames end a gesture."""
    fps = 30
    states, completed = run(gesture_frames(fps, move_sec=0.5, hold_sec=0.5))
    n_moving = round(0.5 * fps)
    assert len(completed) == 1
    assert completed[0].shape[0] == n_moving + 8


def test_continuous_motion_is_cut_at_max_duration():
    fps = 30
    frames = [(make_frame(0.5 + 0.02 * ((i % 2) * 2 - 1)), i / fps) for i in range(int(config.MAX_GESTURE_SEC * fps) + 5)]
    _, completed = run(frames)
    assert len(completed) == 1
    assert completed[0].shape[0] == round(config.MAX_GESTURE_SEC * fps)


def test_irregular_frame_timing_does_not_cause_false_start():
    """Frames arriving in bursts (tiny gaps) with still hands must not look like fast movement."""
    times = np.cumsum([0.09, 0.002, 0.003, 0.15, 0.001, 0.09] * 5)
    frames = [(make_frame(0.5 + 0.0005 * (i % 2)), float(t)) for i, t in enumerate(times)]
    states, completed = run(frames)
    assert set(states) == {STATE_IDLE}
    assert completed == []
