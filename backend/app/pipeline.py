"""Keypoint extraction, preprocessing and feature engineering for inference.

Every step must match ml/notebooks/feature_extraction_pipeline.ipynb and model_training_evaluation.ipynb,
so the model sees exactly the same kind of input at inference time as during training.
"""

import mediapipe as mp
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from .model import artifacts

mp_holistic = mp.solutions.holistic

# ---- Keypoint layout: pose (33) + left hand (21) + right hand (21) + a subset of face landmarks ----
POSE_NUM_LANDMARKS = 33
HAND_NUM_LANDMARKS = 21
LEFT_HAND_START = POSE_NUM_LANDMARKS
RIGHT_HAND_START = LEFT_HAND_START + HAND_NUM_LANDMARKS
FACE_START = RIGHT_HAND_START + HAND_NUM_LANDMARKS
POSE_LEFT_SHOULDER = 11
POSE_RIGHT_SHOULDER = 12

# Face mesh indices kept for the model: eyebrows, eyes and mouth (68 points).
FACE_LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
FACE_RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
FACE_LEFT_EYE = [33, 160, 158, 133, 153, 144, 163, 7, 246, 161, 159, 157, 154, 145, 173]
FACE_RIGHT_EYE = [362, 385, 387, 263, 373, 380, 390, 249, 466, 388, 386, 384, 398, 381, 382]
FACE_MOUTH = [61, 291, 0, 17, 269, 39, 181, 405, 314, 78, 308, 13, 14, 87, 317, 402, 318, 324]
FACE_INDICES = sorted(set(FACE_LEFT_EYEBROW + FACE_RIGHT_EYEBROW + FACE_LEFT_EYE + FACE_RIGHT_EYE + FACE_MOUTH))
FACE_NUM_LANDMARKS = len(FACE_INDICES)
V_JOINTS = POSE_NUM_LANDMARKS + HAND_NUM_LANDMARKS * 2 + FACE_NUM_LANDMARKS

face_index_to_position = {raw_idx: pos for pos, raw_idx in enumerate(FACE_INDICES)}
MOUTH_POSITIONS = [face_index_to_position[i] for i in FACE_MOUTH]
EYES_POSITIONS = [face_index_to_position[i] for i in FACE_LEFT_EYE + FACE_RIGHT_EYE]


def _landmarks_to_array(landmark_list, indices, has_visibility):
    pts = np.empty((len(indices), 4), dtype=np.float32)
    for row, idx in enumerate(indices):
        lm = landmark_list.landmark[idx]
        vis = lm.visibility if has_visibility else 1.0
        pts[row] = (lm.x, lm.y, lm.z, vis)
    return pts


def extract_frame_keypoints(results):
    """MediaPipe Holistic results for one frame -> (V_JOINTS, 4) array of x, y, z, visibility.

    Parts that were not detected in this frame are filled with NaN.
    """
    def part(landmarks, indices, n, has_visibility):
        if landmarks is None:
            return np.full((n, 4), np.nan, dtype=np.float32)
        return _landmarks_to_array(landmarks, indices, has_visibility)

    return np.concatenate([
        part(results.pose_landmarks, range(POSE_NUM_LANDMARKS), POSE_NUM_LANDMARKS, True),
        part(results.left_hand_landmarks, range(HAND_NUM_LANDMARKS), HAND_NUM_LANDMARKS, False),
        part(results.right_hand_landmarks, range(HAND_NUM_LANDMARKS), HAND_NUM_LANDMARKS, False),
        part(results.face_landmarks, FACE_INDICES, FACE_NUM_LANDMARKS, False),
    ], axis=0)


def apply_aspect_ratio_correction(seq, width, height):
    """Scale y by height/width so x and y distances use the same unit (MediaPipe normalises each axis to 0-1)."""
    seq = seq.copy()
    seq[..., 1] = seq[..., 1] * (height / width)
    return seq


def interpolate_missing_keypoints(seq):
    """(T, V, C) with NaN gaps -> same shape, gaps filled by linear interpolation over time (0 if never seen)."""
    t, v, c = seq.shape
    df = pd.DataFrame(seq.reshape(t, v * c))
    df = df.interpolate(method="linear", axis=0, limit_direction="both")
    df = df.ffill().bfill().fillna(0.0)
    return df.to_numpy(dtype=np.float32).reshape(t, v, c)


def normalize_spatial(seq, eps=1e-6):
    """Centre on the mid-shoulder point and divide by shoulder width, per frame."""
    seq = seq.copy()
    left_shoulder = seq[:, POSE_LEFT_SHOULDER, :3]
    right_shoulder = seq[:, POSE_RIGHT_SHOULDER, :3]
    mid_shoulder = (left_shoulder + right_shoulder) / 2.0
    shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder, axis=-1)
    shoulder_dist = np.where(shoulder_dist < eps, eps, shoulder_dist)
    seq[..., :3] = (seq[..., :3] - mid_shoulder[:, None, :]) / shoulder_dist[:, None, None]
    return seq


def resample_temporal(seq, t_fixed):
    """(T_orig, V, C) -> (t_fixed, V, C) by linear interpolation over time."""
    t_orig, v, c = seq.shape
    if t_orig == t_fixed:
        return seq.astype(np.float32)
    x_orig = np.linspace(0.0, 1.0, t_orig)
    x_new = np.linspace(0.0, 1.0, t_fixed)
    flat = seq.reshape(t_orig, v * c)
    interpolator = interp1d(x_orig, flat, axis=0, kind="linear", assume_sorted=True)
    return interpolator(x_new).astype(np.float32).reshape(t_fixed, v, c)


def _compute_hand_relational_features(xyz):
    """Hand-to-face distances (6), hand-to-hand distances (2) and hand angle sin/cos (4) per frame."""
    left_hand = xyz[:, :, LEFT_HAND_START:LEFT_HAND_START + HAND_NUM_LANDMARKS]
    right_hand = xyz[:, :, RIGHT_HAND_START:RIGHT_HAND_START + HAND_NUM_LANDMARKS]
    face = xyz[:, :, FACE_START:FACE_START + len(FACE_INDICES)]

    left_hand_centroid = left_hand.mean(axis=2)
    right_hand_centroid = right_hand.mean(axis=2)
    face_centroid = face.mean(axis=2)
    mouth_centroid = face[:, :, MOUTH_POSITIONS].mean(axis=2)
    eyes_centroid = face[:, :, EYES_POSITIONS].mean(axis=2)
    left_wrist = xyz[:, :, LEFT_HAND_START]
    right_wrist = xyz[:, :, RIGHT_HAND_START]

    def dist(a, b):
        return np.linalg.norm(a - b, axis=-1, keepdims=True)

    hand_face_feats = np.concatenate([
        dist(left_hand_centroid, face_centroid), dist(right_hand_centroid, face_centroid),
        dist(left_hand_centroid, mouth_centroid), dist(right_hand_centroid, mouth_centroid),
        dist(left_hand_centroid, eyes_centroid), dist(right_hand_centroid, eyes_centroid),
    ], axis=-1)
    hand_hand_feats = np.concatenate([
        dist(left_hand_centroid, right_hand_centroid), dist(left_wrist, right_wrist),
    ], axis=-1)

    def hand_angle_sin_cos(wrist, middle_mcp):
        vec = middle_mcp - wrist
        angle = np.arctan2(vec[..., 1], vec[..., 0])
        return np.stack([np.sin(angle), np.cos(angle)], axis=-1)

    # Hand landmark 9 is the middle-finger MCP joint: wrist -> MCP gives the hand's direction.
    angle_feats = np.concatenate([
        hand_angle_sin_cos(left_wrist, xyz[:, :, LEFT_HAND_START + 9]),
        hand_angle_sin_cos(right_wrist, xyz[:, :, RIGHT_HAND_START + 9]),
    ], axis=-1)
    return hand_face_feats, hand_hand_feats, angle_feats


def build_compact_engineered_features(X):
    """(N, T, V, 4) -> (N, T, 264): hand positions + hand velocities (both hands) + relational features."""
    n, t, v, c = X.shape
    xyz = X[..., :3]
    left_hand = xyz[:, :, LEFT_HAND_START:LEFT_HAND_START + HAND_NUM_LANDMARKS]
    right_hand = xyz[:, :, RIGHT_HAND_START:RIGHT_HAND_START + HAND_NUM_LANDMARKS]
    hands_xyz = np.concatenate([left_hand, right_hand], axis=2)
    hands_velocity = np.zeros_like(hands_xyz)
    hands_velocity[:, 1:] = hands_xyz[:, 1:] - hands_xyz[:, :-1]
    hand_face_feats, hand_hand_feats, angle_feats = _compute_hand_relational_features(xyz)
    return np.concatenate([
        hands_xyz.reshape(n, t, -1), hands_velocity.reshape(n, t, -1),
        hand_face_feats, hand_hand_feats, angle_feats,
    ], axis=-1).astype(np.float32)


def build_full_engineered_features(X):
    """(N, T, V, 4) -> (N, T, F): all raw keypoints + all velocities + relational features."""
    n, t, v, c = X.shape
    xyz = X[..., :3]
    velocity = np.zeros_like(xyz)
    velocity[:, 1:] = xyz[:, 1:] - xyz[:, :-1]
    hand_face_feats, hand_hand_feats, angle_feats = _compute_hand_relational_features(xyz)
    return np.concatenate([
        X.reshape(n, t, v * c), velocity.reshape(n, t, v * 3),
        hand_face_feats, hand_hand_feats, angle_feats,
    ], axis=-1).astype(np.float32)


build_features_fn = (
    build_compact_engineered_features if artifacts.feature_set == "compact" else build_full_engineered_features
)


def predict_window(window_raw):
    """Classify one gesture.

    window_raw: (T, V_JOINTS, 4) raw keypoints (aspect-ratio corrected, may contain NaN), any length >= 2.
    Returns an (N_CLASSES,) numpy array of softmax probabilities.
    """
    import torch  # only this function needs torch directly

    window_filled = interpolate_missing_keypoints(window_raw)
    window_normed = normalize_spatial(window_filled)
    window_resampled = resample_temporal(window_normed, artifacts.t_frames)
    window_features = build_features_fn(window_resampled[None])  # (1, T_FRAMES, F)
    if window_features.shape[-1] != artifacts.total_features:
        raise ValueError(
            f"Feature size {window_features.shape[-1]} does not match the trained model "
            f"({artifacts.total_features}); the inference pipeline is out of sync with training."
        )

    flat = window_features.reshape(1, -1)
    scaled = artifacts.scaler.transform(flat).reshape(window_features.shape).astype(np.float32)
    tensor = torch.from_numpy(scaled).transpose(1, 2).to(artifacts.device)  # (1, F, T): channels first

    with torch.no_grad():
        logits = artifacts.model(tensor)
        probs = torch.nn.functional.softmax(logits, dim=1)[0].cpu().numpy()
    return probs
