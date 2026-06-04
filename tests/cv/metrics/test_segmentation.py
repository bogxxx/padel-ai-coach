"""Tests for stroke segmentation from pose time-series."""
from __future__ import annotations

import numpy as np

from padel_ai_coach.cv.metrics.segmentation import (
    StrokeWindow,
    _classify_type_hint,
    _find_peaks,
    _wrist_velocities,
    segment_strokes,
)

# MediaPipe landmark indices
R_WRIST = 16
L_SHOULDER, R_SHOULDER = 11, 12
L_HIP, R_HIP = 23, 24


def _make_landmarks(wrist_x: float = 0.5, wrist_y: float = 0.5, vis: float = 0.9) -> np.ndarray:
    """Create a 33x4 landmark array with controllable wrist position."""
    lm = np.full((33, 4), 0.5, dtype=np.float64)
    lm[:, 3] = vis  # all visible
    lm[R_WRIST, 0] = wrist_x
    lm[R_WRIST, 1] = wrist_y
    # Set shoulders at y=0.35 and hips at y=0.55 for type classification
    lm[L_SHOULDER, 1] = 0.35
    lm[R_SHOULDER, 1] = 0.35
    lm[L_HIP, 1] = 0.55
    lm[R_HIP, 1] = 0.55
    return lm


def _make_stroke_sequence(n: int = 50, spike_at: int = 25, spike_mag: float = 0.15) -> list[tuple[float, np.ndarray]]:
    """Create a pose sequence with a velocity spike at the given frame."""
    frames = []
    for i in range(n):
        x = 0.5
        y = 0.5
        if i == spike_at:
            x += spike_mag
            y -= spike_mag * 0.5
        elif i == spike_at + 1:
            x -= spike_mag * 0.3
            y += spike_mag * 0.2
        frames.append((float(i * 200), _make_landmarks(x, y)))
    return frames


def test_wrist_velocities_detects_spike():
    frames = _make_stroke_sequence(30, spike_at=15, spike_mag=0.2)
    velocities, valid = _wrist_velocities(frames, "right")
    assert len(velocities) == 30
    assert valid[15] or valid[16]  # spike should be visible
    # The spike frame should have the highest velocity
    peak_idx = int(np.argmax(velocities))
    assert peak_idx in (15, 16)


def test_wrist_velocities_invisible_wrist_skipped():
    frames = _make_stroke_sequence(20, spike_at=10)
    # Make wrist invisible at the spike
    frames[10][1][R_WRIST, 3] = 0.1
    velocities, valid = _wrist_velocities(frames, "right")
    assert not valid[10]


def test_find_peaks_basic():
    signal = np.array([0, 0, 0.1, 0.5, 0.8, 0.3, 0.1, 0, 0, 0], dtype=np.float64)
    valid = np.ones(10, dtype=bool)
    peaks = _find_peaks(signal, valid, min_distance=3, threshold_factor=0.5)
    assert 4 in peaks


def test_find_peaks_respects_min_distance():
    signal = np.array([0, 0.5, 0.1, 0.6, 0.1, 0, 0, 0, 0, 0], dtype=np.float64)
    valid = np.ones(10, dtype=bool)
    peaks = _find_peaks(signal, valid, min_distance=5, threshold_factor=0.0)
    # Only one peak should survive due to min_distance
    assert len(peaks) == 1


def test_classify_overhead():
    lm = _make_landmarks(wrist_y=0.2)  # well above shoulders (0.35)
    frames = [(0.0, lm)]
    hint = _classify_type_hint(frames, 0, "right")
    assert hint == "overhead"


def test_classify_groundstroke():
    lm = _make_landmarks(wrist_y=0.7)  # well below hips (0.55)
    frames = [(0.0, lm)]
    hint = _classify_type_hint(frames, 0, "right")
    assert hint == "groundstroke"


def test_classify_volley():
    lm = _make_landmarks(wrist_y=0.45)  # between shoulder and hip
    frames = [(0.0, lm)]
    hint = _classify_type_hint(frames, 0, "right")
    assert hint == "volley"


def test_segment_strokes_finds_spike():
    frames = _make_stroke_sequence(50, spike_at=25, spike_mag=0.2)
    windows = segment_strokes(frames, dominant="right")
    assert len(windows) >= 1
    # The peak should be near frame 25 or 26
    peak_indices = [w.peak_idx for w in windows]
    assert any(24 <= p <= 27 for p in peak_indices)


def test_segment_strokes_empty_on_short_input():
    frames = [(0.0, _make_landmarks()), (200.0, _make_landmarks())]
    windows = segment_strokes(frames)
    assert windows == []


def test_segment_strokes_multiple_spikes():
    """Two well-separated spikes should produce two windows."""
    frames = []
    for i in range(80):
        x = 0.5
        y = 0.5
        if i in (20, 60):
            x += 0.2
            y -= 0.1
        elif i in (21, 61):
            x -= 0.1
            y += 0.05
        frames.append((float(i * 200), _make_landmarks(x, y)))
    windows = segment_strokes(frames, dominant="right", min_peak_distance=10)
    assert len(windows) >= 2


def test_stroke_window_has_correct_timestamps():
    frames = _make_stroke_sequence(50, spike_at=25, spike_mag=0.2)
    windows = segment_strokes(frames, dominant="right")
    if windows:
        w = windows[0]
        assert w.start_ms <= w.peak_ms <= w.end_ms
        assert w.start_idx <= w.peak_idx <= w.end_idx
        assert isinstance(w.type_hint, str)
        assert w.wrist_velocity > 0
