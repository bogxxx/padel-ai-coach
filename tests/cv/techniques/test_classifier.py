"""Tests for rule-based padel stroke classifier."""
from __future__ import annotations

import numpy as np

from padel_ai_coach.cv.techniques.classifier import (
    ClassificationResult,
    StrokeType,
    classify_stroke,
    classify_all_strokes,
)
from padel_ai_coach.cv.metrics.segmentation import StrokeWindow

L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE = 27


def _make_landmarks(
    wrist_y: float = 0.5,
    elbow_angle_hint: str = "bent",
    shoulder_rot: float = 0.0,
    vis: float = 0.9,
) -> np.ndarray:
    """Create landmarks with controllable wrist height and elbow angle."""
    lm = np.full((33, 4), 0.5, dtype=np.float64)
    lm[:, 3] = vis

    # Shoulders at y=0.35
    lm[L_SHOULDER] = [0.45, 0.35, 0.0, vis]
    lm[R_SHOULDER] = [0.55 + shoulder_rot, 0.35, 0.0, vis]

    # Hips at y=0.55
    lm[L_HIP] = [0.45, 0.55, 0.0, vis]
    lm[R_HIP] = [0.55, 0.55, 0.0, vis]

    # Knees and ankles
    lm[L_KNEE] = [0.45, 0.70, 0.0, vis]
    lm[R_KNEE] = [0.55, 0.70, 0.0, vis]
    lm[L_ANKLE] = [0.45, 0.85, 0.0, vis]

    # Wrist position
    lm[R_WRIST] = [0.65, wrist_y, 0.0, vis]

    # Elbow: position determines angle
    if elbow_angle_hint == "extended":
        # Straight arm: shoulder-elbow-wrist roughly collinear
        lm[R_ELBOW] = [0.60, (0.35 + wrist_y) / 2, 0.0, vis]
    else:
        # Bent arm
        lm[R_ELBOW] = [0.58, 0.42, 0.0, vis]

    return lm


def _make_window(velocity: float = 0.05, hip_drop: float = 0.01) -> StrokeWindow:
    return StrokeWindow(
        start_idx=0, peak_idx=0, end_idx=0,
        start_ms=0, peak_ms=0, end_ms=0,
        type_hint="unknown",
        wrist_velocity=velocity,
        hip_drop=hip_drop,
    )


def test_overhead_high_velocity_is_remate():
    lm = _make_landmarks(wrist_y=0.2, elbow_angle_hint="extended")
    frames = [(0.0, lm)]
    window = _make_window(velocity=0.12)
    result = classify_stroke(frames, window, dominant="right")
    assert result.stroke_type == StrokeType.REMATE
    assert result.parent_category == "overhead"


def test_overhead_low_velocity_is_bandeja():
    lm = _make_landmarks(wrist_y=0.2, elbow_angle_hint="bent")
    frames = [(0.0, lm)]
    window = _make_window(velocity=0.03)
    result = classify_stroke(frames, window, dominant="right")
    assert result.stroke_type == StrokeType.BANDEJA
    assert result.parent_category == "overhead"


def test_overhead_with_rotation_is_vibora():
    lm = _make_landmarks(wrist_y=0.2, shoulder_rot=0.12)
    frames = [(0.0, lm)]
    window = _make_window(velocity=0.06)
    result = classify_stroke(frames, window, dominant="right")
    assert result.stroke_type == StrokeType.VIBORA
    assert result.parent_category == "overhead"


def test_low_wrist_is_groundstroke():
    lm = _make_landmarks(wrist_y=0.7, shoulder_rot=0.05)
    frames = [(0.0, lm)]
    window = _make_window(velocity=0.05)
    result = classify_stroke(frames, window, dominant="right")
    assert result.stroke_type == StrokeType.FOREHAND
    assert result.parent_category == "groundstroke"


def test_low_wrist_negative_rotation_is_backhand():
    # shoulder_rot=-0.15 makes R_SHOULDER.x < L_SHOULDER.x → negative rotation → backhand
    lm = _make_landmarks(wrist_y=0.7, shoulder_rot=-0.15)
    frames = [(0.0, lm)]
    window = _make_window(velocity=0.05)
    result = classify_stroke(frames, window, dominant="right")
    assert result.stroke_type == StrokeType.BACKHAND


def test_mid_height_near_net_is_volea():
    lm = _make_landmarks(wrist_y=0.45)
    frames = [(0.0, lm)]
    window = _make_window(velocity=0.03)
    result = classify_stroke(frames, window, dominant="right", court_y_m=11.0)
    assert result.stroke_type == StrokeType.VOLEA
    assert result.parent_category == "volley"


def test_mid_height_compact_swing_is_volea():
    lm = _make_landmarks(wrist_y=0.45)
    frames = [(0.0, lm)]
    window = _make_window(velocity=0.02)
    result = classify_stroke(frames, window, dominant="right")
    assert result.stroke_type == StrokeType.VOLEA


def test_classify_all_strokes_returns_list():
    lm1 = _make_landmarks(wrist_y=0.2, elbow_angle_hint="extended")
    lm2 = _make_landmarks(wrist_y=0.7, shoulder_rot=0.05)
    frames = [(0.0, lm1), (200.0, lm2)]
    windows = [
        StrokeWindow(0, 0, 0, 0, 0, 0, "overhead", 0.12, 0.01),
        StrokeWindow(1, 1, 1, 200, 200, 200, "groundstroke", 0.05, 0.01),
    ]
    results = classify_all_strokes(frames, windows, dominant="right")
    assert len(results) == 2
    assert all(isinstance(r, ClassificationResult) for r in results)


def test_classification_confidence_in_range():
    lm = _make_landmarks(wrist_y=0.3)
    frames = [(0.0, lm)]
    window = _make_window(velocity=0.05)
    result = classify_stroke(frames, window, dominant="right")
    assert 0.0 <= result.confidence <= 1.0
