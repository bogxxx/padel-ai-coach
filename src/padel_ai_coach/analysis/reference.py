"""Pro reference comparison via Dynamic Time Warping (DTW).

Compares a player's stroke joint trajectories against idealized reference
movements. Uses a pure-NumPy DTW implementation — no additional dependencies
beyond the GEN-001 stack.

Reference data is synthetic "textbook" joint-angle trajectories based on
padel coaching literature, not recorded from a specific professional.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from padel_ai_coach.cv.metrics.segmentation import StrokeWindow

# MediaPipe landmark indices for the joints we compare
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24

# Joints tracked for DTW comparison (body-relative angles)
_TRACKED_JOINTS = [
    ("shoulder", L_SHOULDER, R_SHOULDER),
    ("elbow_r", R_SHOULDER, R_ELBOW, R_WRIST),
    ("elbow_l", L_SHOULDER, L_ELBOW, L_WRIST),
    ("hip_center", L_HIP, R_HIP),
]


@dataclass
class ReferenceComparison:
    """Result of comparing a player stroke to a reference."""

    stroke_type: str
    similarity: float  # 0.0 (completely different) to 1.0 (identical)
    dtw_distance: float  # raw DTW distance (lower = more similar)
    divergence_frames: list[int]  # frame indices where player diverges most
    notes: list[str] = field(default_factory=list)


def _angle_3pt(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b in radians."""
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return float(np.arccos(np.clip(cos, -1.0, 1.0)))


def _extract_joint_trajectory(
    frames: list[tuple[float, np.ndarray]],
    window: StrokeWindow,
    dominant: str = "right",
) -> np.ndarray:
    """Extract a normalized joint-angle trajectory for the stroke window.

    Returns an Nx3 array: [elbow_angle, shoulder_elevation, wrist_height]
    normalized to [0, 1] range.
    """
    start = max(0, window.start_idx)
    end = min(len(frames), window.end_idx + 1)

    elbow_idx = R_ELBOW if dominant == "right" else L_ELBOW
    shoulder_idx = R_SHOULDER if dominant == "right" else L_SHOULDER
    wrist_idx = R_WRIST if dominant == "right" else L_WRIST

    trajectory: list[list[float]] = []
    for i in range(start, end):
        _, lm = frames[i]

        # Elbow angle
        elbow_angle = _angle_3pt(
            lm[shoulder_idx, :2], lm[elbow_idx, :2], lm[wrist_idx, :2]
        )

        # Shoulder elevation (wrist y relative to shoulder y)
        shoulder_y = (lm[L_SHOULDER, 1] + lm[R_SHOULDER, 1]) / 2.0
        wrist_elevation = shoulder_y - lm[wrist_idx, 1]  # positive = above

        # Wrist height (absolute normalized y)
        wrist_height = lm[wrist_idx, 1]

        trajectory.append([elbow_angle, wrist_elevation, wrist_height])

    if not trajectory:
        return np.zeros((1, 3), dtype=np.float64)

    arr = np.array(trajectory, dtype=np.float64)

    # Normalize each feature to [0, 1]
    for col in range(arr.shape[1]):
        col_min = arr[:, col].min()
        col_max = arr[:, col].max()
        rng = col_max - col_min
        if rng > 1e-8:
            arr[:, col] = (arr[:, col] - col_min) / rng

    return arr


def _dtw_distance(seq_a: np.ndarray, seq_b: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute DTW distance between two multi-dimensional sequences.

    Returns (distance, cost_matrix). Pure NumPy, no external dependencies.
    """
    n, m = len(seq_a), len(seq_b)
    cost = np.full((n + 1, m + 1), np.inf, dtype=np.float64)
    cost[0, 0] = 0.0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = float(np.linalg.norm(seq_a[i - 1] - seq_b[j - 1]))
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])

    return float(cost[n, m]), cost


def _dtw_path(cost: np.ndarray) -> list[tuple[int, int]]:
    """Backtrack the optimal DTW alignment path."""
    n, m = cost.shape[0] - 1, cost.shape[1] - 1
    path = [(n, m)]
    i, j = n, m
    while i > 1 or j > 1:
        candidates = []
        if i > 1:
            candidates.append((cost[i - 1, j], i - 1, j))
        if j > 1:
            candidates.append((cost[i, j - 1], i, j - 1))
        if i > 1 and j > 1:
            candidates.append((cost[i - 1, j - 1], i - 1, j - 1))
        _, i, j = min(candidates)
        path.append((i, j))
    path.reverse()
    return path


def _find_divergence_frames(
    path: list[tuple[int, int]],
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    top_k: int = 3,
) -> list[int]:
    """Find the frames where the player diverges most from the reference."""
    frame_errors: list[tuple[int, float]] = []
    for i, j in path:
        if i > 0 and j > 0 and i <= len(seq_a) and j <= len(seq_b):
            err = float(np.linalg.norm(seq_a[i - 1] - seq_b[j - 1]))
            frame_errors.append((i - 1, err))

    frame_errors.sort(key=lambda x: x[1], reverse=True)
    return [f for f, _ in frame_errors[:top_k]]


# ── Reference trajectories (synthetic "textbook" movements) ──────────────

def _reference_bandeja() -> np.ndarray:
    """Idealized bandeja: controlled overhead, moderate elbow bend, smooth arc."""
    n = 15
    t = np.linspace(0, 1, n)
    elbow = 0.3 + 0.4 * np.sin(np.pi * t)  # moderate bend
    elevation = 0.6 * np.sin(np.pi * t)  # wrist rises then falls
    height = 0.5 - 0.3 * np.sin(np.pi * t)  # wrist goes up (lower y)
    return np.column_stack([elbow, elevation, height])


def _reference_remate() -> np.ndarray:
    """Idealized remate: full extension, explosive, high contact."""
    n = 12
    t = np.linspace(0, 1, n)
    elbow = 0.2 + 0.8 * t  # extends fully
    elevation = 0.8 * np.sin(np.pi * t)  # high arc
    height = 0.4 - 0.35 * np.sin(np.pi * t)  # very high contact
    return np.column_stack([elbow, elevation, height])


def _reference_volea() -> np.ndarray:
    """Idealized volea: compact, short swing, minimal backswing."""
    n = 8
    t = np.linspace(0, 1, n)
    elbow = 0.4 + 0.2 * np.sin(np.pi * t)  # slight bend
    elevation = 0.2 * np.sin(np.pi * t)  # minimal elevation change
    height = 0.5 - 0.1 * np.sin(np.pi * t)  # stays mid-height
    return np.column_stack([elbow, elevation, height])


def _reference_forehand() -> np.ndarray:
    """Idealized forehand groundstroke: unit turn, forward swing, follow-through."""
    n = 18
    t = np.linspace(0, 1, n)
    elbow = 0.3 + 0.5 * np.sin(np.pi * t)  # extends through contact
    elevation = -0.1 + 0.3 * np.sin(np.pi * t)  # low to mid
    height = 0.6 - 0.15 * np.sin(np.pi * t)  # below shoulder
    return np.column_stack([elbow, elevation, height])


_REFERENCES: dict[str, np.ndarray] = {
    "bandeja": _reference_bandeja(),
    "remate": _reference_remate(),
    "volea": _reference_volea(),
    "forehand": _reference_forehand(),
    "vibora": _reference_bandeja(),  # similar to bandeja with more rotation
    "backhand": _reference_forehand(),  # mirrored forehand
    "overhead": _reference_bandeja(),  # generic overhead ≈ bandeja
    "groundstroke": _reference_forehand(),  # generic ≈ forehand
}


def compare_to_reference(
    frames: list[tuple[float, np.ndarray]],
    window: StrokeWindow,
    stroke_type: str,
    *,
    dominant: str = "right",
) -> ReferenceComparison:
    """Compare a player's stroke to the reference trajectory for that type.

    Returns a ReferenceComparison with similarity in [0, 1].
    """
    player_traj = _extract_joint_trajectory(frames, window, dominant)

    ref_key = stroke_type.lower()
    if ref_key not in _REFERENCES:
        ref_key = "forehand"  # fallback

    ref_traj = _REFERENCES[ref_key]

    # Normalize reference the same way
    ref_norm = ref_traj.copy()
    for col in range(ref_norm.shape[1]):
        col_min = ref_norm[:, col].min()
        col_max = ref_norm[:, col].max()
        rng = col_max - col_min
        if rng > 1e-8:
            ref_norm[:, col] = (ref_norm[:, col] - col_min) / rng

    dtw_dist, cost = _dtw_distance(player_traj, ref_norm)
    path = _dtw_path(cost)
    divergence = _find_divergence_frames(path, player_traj, ref_norm)

    # Convert distance to similarity [0, 1]
    # Normalize by path length to make it scale-independent
    path_len = max(len(path), 1)
    normalized_dist = dtw_dist / path_len
    similarity = float(np.exp(-normalized_dist * 2.0))  # exponential decay

    notes: list[str] = []
    if similarity < 0.4:
        notes.append(f"Значительное отклонение от эталона {stroke_type}.")
    elif similarity < 0.7:
        notes.append(f"Умеренное отклонение от эталона {stroke_type}.")
    else:
        notes.append(f"Движение близко к эталону {stroke_type}.")

    return ReferenceComparison(
        stroke_type=stroke_type,
        similarity=round(similarity, 3),
        dtw_distance=round(dtw_dist, 4),
        divergence_frames=[window.start_idx + f for f in divergence],
        notes=notes,
    )
