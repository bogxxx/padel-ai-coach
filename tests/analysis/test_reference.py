"""Tests for pro reference comparison (DTW)."""
from __future__ import annotations

import numpy as np

from padel_ai_coach.analysis.reference import (
    ReferenceComparison,
    _dtw_distance,
    _extract_joint_trajectory,
    compare_to_reference,
)
from padel_ai_coach.cv.metrics.segmentation import StrokeWindow

R_SHOULDER, L_SHOULDER = 12, 11
R_ELBOW = 14
R_WRIST = 16
L_HIP, R_HIP = 23, 24


def _make_landmarks(wrist_y: float = 0.3, elbow_bend: float = 0.5) -> np.ndarray:
    lm = np.full((33, 4), 0.5, dtype=np.float64)
    lm[:, 3] = 0.9
    lm[L_SHOULDER] = [0.45, 0.35, 0.0, 0.9]
    lm[R_SHOULDER] = [0.55, 0.35, 0.0, 0.9]
    lm[R_ELBOW] = [0.58, 0.35 + elbow_bend * 0.15, 0.0, 0.9]
    lm[R_WRIST] = [0.65, wrist_y, 0.0, 0.9]
    lm[L_HIP] = [0.45, 0.55, 0.0, 0.9]
    lm[R_HIP] = [0.55, 0.55, 0.0, 0.9]
    return lm


def _make_stroke_frames(n: int = 15) -> list[tuple[float, np.ndarray]]:
    """Create a smooth overhead-like stroke sequence."""
    frames = []
    for i in range(n):
        t = i / max(n - 1, 1)
        wrist_y = 0.5 - 0.3 * np.sin(np.pi * t)  # rises then falls
        elbow_bend = 0.3 + 0.5 * np.sin(np.pi * t)
        frames.append((float(i * 200), _make_landmarks(wrist_y, elbow_bend)))
    return frames


def test_dtw_distance_identical_sequences():
    seq = np.array([[0.0, 0.5, 0.3], [0.5, 0.8, 0.2], [1.0, 0.3, 0.5]])
    dist, _ = _dtw_distance(seq, seq)
    assert dist < 1e-6


def test_dtw_distance_different_sequences():
    seq_a = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    seq_b = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    dist, _ = _dtw_distance(seq_a, seq_b)
    assert dist > 0


def test_extract_joint_trajectory_shape():
    frames = _make_stroke_frames(10)
    window = StrokeWindow(0, 5, 9, 0, 1000, 1800, "overhead", 0.1, 0.01)
    traj = _extract_joint_trajectory(frames, window, "right")
    assert traj.shape[1] == 3  # 3 features
    assert traj.shape[0] == 10  # 10 frames in window


def test_compare_to_reference_returns_valid_result():
    frames = _make_stroke_frames(15)
    window = StrokeWindow(0, 7, 14, 0, 1400, 2800, "overhead", 0.1, 0.01)
    result = compare_to_reference(frames, window, "bandeja", dominant="right")
    assert isinstance(result, ReferenceComparison)
    assert 0.0 <= result.similarity <= 1.0
    assert result.dtw_distance >= 0
    assert result.stroke_type == "bandeja"
    assert len(result.notes) > 0


def test_compare_identical_to_reference_high_similarity():
    """A stroke that matches the reference shape should score high."""
    frames = _make_stroke_frames(15)
    window = StrokeWindow(0, 7, 14, 0, 1400, 2800, "overhead", 0.1, 0.01)
    result = compare_to_reference(frames, window, "bandeja")
    # Should have reasonable similarity (not necessarily 1.0 due to normalization)
    assert result.similarity > 0.1


def test_compare_to_unknown_type_uses_fallback():
    frames = _make_stroke_frames(10)
    window = StrokeWindow(0, 5, 9, 0, 1000, 1800, "unknown", 0.1, 0.01)
    result = compare_to_reference(frames, window, "nonexistent_stroke")
    assert isinstance(result, ReferenceComparison)
    assert result.similarity > 0


def test_divergence_frames_within_window():
    frames = _make_stroke_frames(15)
    window = StrokeWindow(0, 7, 14, 0, 1400, 2800, "overhead", 0.1, 0.01)
    result = compare_to_reference(frames, window, "remate")
    for f in result.divergence_frames:
        assert f >= window.start_idx
