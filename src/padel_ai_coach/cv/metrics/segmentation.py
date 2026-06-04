"""Stroke segmentation from pose time-series (ARCH-003 technique detection).

Detects stroke windows by finding velocity spikes in the dominant wrist
trajectory. Each window captures the preparation, peak, and follow-through
phases of a single stroke. A coarse type hint is assigned based on wrist
height relative to the shoulder at the peak frame.

No ML model is used — this is pure signal processing on MediaPipe landmarks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# MediaPipe Pose landmark indices
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24


def _vis(lm: np.ndarray, idx: int) -> float:
    return float(lm[idx, 3])


@dataclass
class StrokeWindow:
    """A detected stroke event within the pose time-series."""

    start_idx: int
    peak_idx: int
    end_idx: int
    start_ms: float
    peak_ms: float
    end_ms: float
    type_hint: str  # "overhead" | "groundstroke" | "volley" | "unknown"
    wrist_velocity: float  # peak velocity (normalized coords / frame)
    hip_drop: float  # max hip drop in the window (positive = downward)


def _wrist_velocities(
    frames: list[tuple[float, np.ndarray]],
    dominant: str = "right",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame wrist velocity magnitude and visibility mask.

    Returns (velocities, valid_mask) arrays of length len(frames).
    """
    wrist_idx = R_WRIST if dominant == "right" else L_WRIST
    n = len(frames)
    velocities = np.zeros(n, dtype=np.float64)
    valid = np.zeros(n, dtype=bool)

    for i in range(1, n):
        _, lm_prev = frames[i - 1]
        _, lm_curr = frames[i]
        if _vis(lm_prev, wrist_idx) < 0.5 or _vis(lm_curr, wrist_idx) < 0.5:
            continue
        dx = lm_curr[wrist_idx, 0] - lm_prev[wrist_idx, 0]
        dy = lm_curr[wrist_idx, 1] - lm_prev[wrist_idx, 1]
        velocities[i] = np.hypot(dx, dy)
        valid[i] = True

    return velocities, valid


def _gaussian_smooth(arr: np.ndarray, sigma: int = 3) -> np.ndarray:
    """1D Gaussian smoothing with reflect padding."""
    if len(arr) < 2 * sigma + 1:
        return arr.copy()
    kernel_size = 2 * sigma + 1
    x = np.arange(kernel_size) - sigma
    kernel = np.exp(-0.5 * (x / max(sigma * 0.5, 1)) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(arr, sigma, mode="reflect")
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


def _find_peaks(
    signal: np.ndarray,
    valid: np.ndarray,
    min_distance: int = 5,
    threshold_factor: float = 1.5,
) -> list[int]:
    """Find peaks in signal above adaptive threshold, with minimum distance."""
    valid_vals = signal[valid]
    if len(valid_vals) < 3:
        return []
    mean_val = float(np.mean(valid_vals))
    std_val = float(np.std(valid_vals))
    threshold = mean_val + threshold_factor * std_val
    if threshold < 0.005:  # absolute minimum to avoid noise peaks
        threshold = 0.005

    peaks: list[int] = []
    for i in range(1, len(signal) - 1):
        if not valid[i]:
            continue
        if signal[i] <= threshold:
            continue
        if signal[i] >= signal[i - 1] and signal[i] >= signal[i + 1]:
            # Check minimum distance from last peak
            if peaks and (i - peaks[-1]) < min_distance:
                # Keep the higher peak
                if signal[i] > signal[peaks[-1]]:
                    peaks[-1] = i
            else:
                peaks.append(i)
    return peaks


def _classify_type_hint(
    frames: list[tuple[float, np.ndarray]],
    peak_idx: int,
    dominant: str = "right",
) -> str:
    """Coarse stroke type from wrist height at peak relative to shoulder."""
    _, lm = frames[peak_idx]
    wrist_idx = R_WRIST if dominant == "right" else L_WRIST
    shoulder_y = (lm[L_SHOULDER, 1] + lm[R_SHOULDER, 1]) / 2.0
    hip_y = (lm[L_HIP, 1] + lm[R_HIP, 1]) / 2.0
    wrist_y = lm[wrist_idx, 1]

    # In normalized image coords, y increases downward
    if wrist_y < shoulder_y - 0.05:
        return "overhead"
    if wrist_y > hip_y + 0.05:
        return "groundstroke"
    return "volley"


def _hip_drop_in_window(
    frames: list[tuple[float, np.ndarray]],
    start: int,
    end: int,
) -> float:
    """Max downward hip displacement within the window (positive = drop)."""
    hip_ys: list[float] = []
    for i in range(start, min(end + 1, len(frames))):
        _, lm = frames[i]
        if _vis(lm, L_HIP) >= 0.5 and _vis(lm, R_HIP) >= 0.5:
            hip_ys.append((lm[L_HIP, 1] + lm[R_HIP, 1]) / 2.0)
    if len(hip_ys) < 2:
        return 0.0
    # In image coords, y increases downward, so a drop = increase in y
    return float(max(hip_ys) - min(hip_ys))


def segment_strokes(
    frames: list[tuple[float, np.ndarray]],
    *,
    dominant: str = "right",
    window_radius: int = 10,
    min_peak_distance: int = 5,
    threshold_factor: float = 1.5,
) -> list[StrokeWindow]:
    """Detect stroke windows from wrist velocity spikes in the pose series.

    Args:
        frames: List of (timestamp_ms, landmarks_33x4) tuples.
        dominant: "right" or "left" — which wrist to track.
        window_radius: Frames before/after peak to include in the window.
        min_peak_distance: Minimum frames between consecutive peaks.
        threshold_factor: Multiplier on std for peak detection threshold.

    Returns:
        List of StrokeWindow sorted by peak timestamp.
    """
    if len(frames) < 5:
        return []

    velocities, valid = _wrist_velocities(frames, dominant)
    smoothed = _gaussian_smooth(velocities, sigma=3)

    peaks = _find_peaks(smoothed, valid, min_peak_distance, threshold_factor)

    windows: list[StrokeWindow] = []
    for peak in peaks:
        start = max(0, peak - window_radius)
        end = min(len(frames) - 1, peak + window_radius)

        type_hint = _classify_type_hint(frames, peak, dominant)
        hip_drop = _hip_drop_in_window(frames, start, end)

        windows.append(StrokeWindow(
            start_idx=start,
            peak_idx=peak,
            end_idx=end,
            start_ms=frames[start][0],
            peak_ms=frames[peak][0],
            end_ms=frames[end][0],
            type_hint=type_hint,
            wrist_velocity=float(smoothed[peak]),
            hip_drop=hip_drop,
        ))

    return windows
