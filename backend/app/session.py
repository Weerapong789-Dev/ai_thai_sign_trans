"""Per-connection state for /ws/infer.

Each WebSocket connection gets its own MediaPipe Holistic instance (not safe to share between connections)
and its own GestureStateMachine.
"""

import cv2
import numpy as np

from . import config
from .gesture import GestureStateMachine
from .model import artifacts
from .pipeline import apply_aspect_ratio_correction, extract_frame_keypoints, mp_holistic, predict_window


def _landmark_list_to_xy(landmark_list):
    """MediaPipe landmark list -> [[x, y], ...] normalised to 0-1, or None if that part wasn't detected.

    Only x and y are sent: the client just draws them on a 2D canvas.
    """
    if landmark_list is None:
        return None
    return [[round(lm.x, 4), round(lm.y, 4)] for lm in landmark_list.landmark]


def _extract_landmarks_for_client(results):
    """Pose and both hands for the browser's skeleton overlay (face points are not drawn, so not sent)."""
    return {
        "pose": _landmark_list_to_xy(results.pose_landmarks),
        "left_hand": _landmark_list_to_xy(results.left_hand_landmarks),
        "right_hand": _landmark_list_to_xy(results.right_hand_landmarks),
    }


class InferenceSession:
    def __init__(self):
        self.holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=config.MODEL_COMPLEXITY,
            refine_face_landmarks=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.gsm = GestureStateMachine(self._handle_gesture_complete)
        self._pending_predictions = []

    def _handle_gesture_complete(self, window_raw):
        probs = predict_window(window_raw)
        top_idx = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        self._pending_predictions.append({
            "type": "prediction",
            "class_name": artifacts.label_map[top_idx],
            "confidence": confidence,
            "is_confident": confidence >= config.CONFIDENCE_THRESHOLD,
        })

    def process_frame(self, frame_bgr, timestamp):
        """Run one decoded frame through MediaPipe and the gesture state machine.

        frame_bgr: (H, W, 3) BGR image. timestamp: when the frame arrived, in seconds (monotonic clock).
        Returns the messages to send back: a prediction if a gesture just ended, then always one status.
        """
        height, width = frame_bgr.shape[:2]  # per frame, so a resolution change mid-session stays correct

        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self.holistic.process(image_rgb)

        kp = extract_frame_keypoints(results)
        kp = apply_aspect_ratio_correction(kp[None], width, height)[0]
        state, _velocity = self.gsm.step(kp, timestamp)

        messages = list(self._pending_predictions)
        self._pending_predictions.clear()
        messages.append({
            "type": "status",
            "state": state,
            "landmarks": _extract_landmarks_for_client(results),
        })
        return messages

    def close(self):
        self.holistic.close()
