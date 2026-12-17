"""Gesture-boundary detection: decides where a sign starts and ends from how fast the hands move.

Same idea as step 7 of ml/notebooks/webcam_inference.ipynb, but measured in seconds instead of frames, so
the behaviour does not change with the client's frame rate. With the default settings and a 30 fps client
it reproduces the notebook exactly (start/stop velocity 0.04/0.02 per frame, 8 still frames to stop,
10 frames minimum, 90 frames maximum).
"""

import numpy as np

from . import config
from .pipeline import LEFT_HAND_START, RIGHT_HAND_START, normalize_spatial

STATE_IDLE = "idle"
STATE_RECORDING = "recording"

# Frame interval estimate: smoothed so network jitter doesn't turn into velocity spikes, and clamped so a
# burst of frames (tiny gap) or a pause (huge gap) can't produce extreme values.
_DT_SMOOTHING = 0.3
_DT_MIN, _DT_MAX = 1 / 60, 0.5
_EPS = 1e-6  # tolerance for comparing accumulated float durations with the thresholds


def compute_wrist_displacement(prev_kp_norm, curr_kp_norm):
    """Total distance both wrists moved between two normalised frames, in shoulder-widths.

    prev_kp_norm / curr_kp_norm: (V, 4) normalised keypoints. A wrist that is missing (NaN) in either
    frame contributes 0. Returns 0.0 when there is no previous frame.
    """
    if prev_kp_norm is None:
        return 0.0

    def safe_dist(a, b):
        if np.any(np.isnan(a)) or np.any(np.isnan(b)):
            return 0.0
        return float(np.linalg.norm(a - b))

    return (
        safe_dist(prev_kp_norm[LEFT_HAND_START, :3], curr_kp_norm[LEFT_HAND_START, :3])
        + safe_dist(prev_kp_norm[RIGHT_HAND_START, :3], curr_kp_norm[RIGHT_HAND_START, :3])
    )


class GestureStateMachine:
    """IDLE <-> RECORDING state machine driven by hand velocity.

    While RECORDING it buffers raw frames; when the hands have been still long enough (or the gesture hits
    the maximum length) it calls on_gesture_complete(window_raw) once with the variable-length buffer.
    """

    def __init__(self, on_gesture_complete):
        self.on_gesture_complete = on_gesture_complete
        self.state = STATE_IDLE
        self.recording_buffer = []
        self.prev_kp_norm = None
        self.prev_t = None
        self.dt = None  # smoothed seconds between frames
        self.gesture_start_t = None
        self.still_since_t = None

    def _update_frame_interval(self, t):
        if self.prev_t is not None:
            observed = min(max(t - self.prev_t, _DT_MIN), _DT_MAX)
            self.dt = observed if self.dt is None else (1 - _DT_SMOOTHING) * self.dt + _DT_SMOOTHING * observed
        self.prev_t = t

    def step(self, raw_kp, t):
        """Feed one frame.

        raw_kp: (V, 4) keypoints of the latest frame (aspect-ratio corrected, not yet normalised).
        t: time the frame was captured or received, in seconds (any monotonic clock).
        Returns (state, velocity in shoulder-widths per second).
        """
        self._update_frame_interval(t)
        curr_kp_norm = normalize_spatial(raw_kp[None])[0]
        displacement = compute_wrist_displacement(self.prev_kp_norm, curr_kp_norm)
        self.prev_kp_norm = curr_kp_norm
        velocity = displacement / self.dt if self.dt else 0.0

        if self.state == STATE_IDLE:
            if velocity > config.VELOCITY_START_PER_SEC:
                self.state = STATE_RECORDING
                self.recording_buffer = [raw_kp]
                self.gesture_start_t = t
                self.still_since_t = None
            return self.state, velocity

        self.recording_buffer.append(raw_kp)
        if velocity < config.VELOCITY_STOP_PER_SEC:
            if self.still_since_t is None:
                self.still_since_t = t
        else:
            self.still_since_t = None

        # Durations include the current frame's own interval, so N frames at 30 fps count as N/30 s.
        gesture_sec = t - self.gesture_start_t + self.dt
        still_sec = t - self.still_since_t + self.dt if self.still_since_t is not None else 0.0

        should_stop = (
            (still_sec + _EPS >= config.STOP_PATIENCE_SEC and gesture_sec + _EPS >= config.MIN_GESTURE_SEC)
            or gesture_sec + _EPS >= config.MAX_GESTURE_SEC
        )
        if should_stop:
            window_raw = np.stack(self.recording_buffer, axis=0)
            if len(window_raw) >= 2:  # temporal resampling needs at least two frames
                self.on_gesture_complete(window_raw)
            self.state = STATE_IDLE
            self.recording_buffer = []
            self.gesture_start_t = None
            self.still_since_t = None

        return self.state, velocity
