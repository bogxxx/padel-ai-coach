"""Rule-based padel stroke classifier (ARCH-003 technique taxonomy).

Classifies stroke windows into the padel-specific vocabulary defined in
ARCH-003 Key Definitions: bandeja, vibora, remate, volea, bajada, globo,
forehand, backhand. Uses a decision tree on pose features — no ML training
required.

The classifier implements the TechniqueDetector concept from ARCH-003:
it takes a pose series and stroke windows and returns labeled events.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from padel_ai_coach.cv.ball.models import BallTrajectory, ContactPoint, TrajectoryType
from padel_ai_coach.cv.metrics.segmentation import StrokeWindow

# MediaPipe Pose landmark indices
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26


class StrokeType(str, Enum):
    """Padel stroke taxonomy per ARCH-003 Key Definitions."""

    BANDEJA = "bandeja"
    VIBORA = "vibora"
    REMATE = "remate"
    VOLEA = "volea"
    BAJADA = "bajada"
    GLOBO = "globo"
    FOREHAND = "forehand"
    BACKHAND = "backhand"
    OVERHEAD_GENERIC = "overhead"
    GROUNDSTROKE_GENERIC = "groundstroke"
    UNKNOWN = "unknown"


@dataclass
class ClassificationResult:
    """Classification output for a single stroke window."""

    stroke_type: StrokeType
    confidence: float  # [0, 1]
    parent_category: str  # "overhead" | "volley" | "groundstroke" | "defense"
    features: dict  # diagnostic features used for classification


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle at vertex b in degrees."""
    ba = a - b
    bc = c - b
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def _vis(lm: np.ndarray, idx: int) -> float:
    return float(lm[idx, 3])


def _extract_features(
    frames: list[tuple[float, np.ndarray]],
    window: StrokeWindow,
    dominant: str = "right",
) -> dict:
    """Extract classification features from the pose sequence within a stroke window."""
    peak = min(window.peak_idx, len(frames) - 1)
    _, lm_peak = frames[peak]

    wrist_idx = R_WRIST if dominant == "right" else L_WRIST
    elbow_idx = R_ELBOW if dominant == "right" else L_ELBOW
    shoulder_idx = R_SHOULDER if dominant == "right" else L_SHOULDER

    shoulder_y = (lm_peak[L_SHOULDER, 1] + lm_peak[R_SHOULDER, 1]) / 2.0
    hip_y = (lm_peak[L_HIP, 1] + lm_peak[R_HIP, 1]) / 2.0
    wrist_y = lm_peak[wrist_idx, 1]
    wrist_x = lm_peak[wrist_idx, 0]

    # Elbow angle at peak
    elbow_angle = 0.0
    if all(_vis(lm_peak, i) >= 0.5 for i in [shoulder_idx, elbow_idx, wrist_idx]):
        elbow_angle = _angle(
            lm_peak[shoulder_idx, :2],
            lm_peak[elbow_idx, :2],
            lm_peak[wrist_idx, :2],
        )

    # Shoulder rotation: difference between left and right shoulder x
    shoulder_rotation = lm_peak[R_SHOULDER, 0] - lm_peak[L_SHOULDER, 0]

    # Hip rotation
    hip_rotation = lm_peak[R_HIP, 0] - lm_peak[L_HIP, 0]

    # Wrist velocity at peak (from segmentation)
    wrist_velocity = window.wrist_velocity

    # Wrist height relative to shoulder and hip
    wrist_above_shoulder = shoulder_y - wrist_y  # positive = above
    wrist_below_hip = wrist_y - hip_y  # positive = below

    # Arm extension: how far wrist is from shoulder horizontally
    arm_extension = abs(wrist_x - lm_peak[shoulder_idx, 0])

    # Knee flexion at peak
    knee_angle = 0.0
    if all(_vis(lm_peak, i) >= 0.5 for i in [L_HIP, L_KNEE, 27]):
        knee_angle = _angle(lm_peak[L_HIP, :2], lm_peak[L_KNEE, :2], lm_peak[27, :2])

    return {
        "wrist_above_shoulder": wrist_above_shoulder,
        "wrist_below_hip": wrist_below_hip,
        "elbow_angle": elbow_angle,
        "shoulder_rotation": shoulder_rotation,
        "hip_rotation": hip_rotation,
        "wrist_velocity": wrist_velocity,
        "arm_extension": arm_extension,
        "knee_angle": knee_angle,
        "hip_drop": window.hip_drop,
    }


def classify_stroke(
    frames: list[tuple[float, np.ndarray]],
    window: StrokeWindow,
    *,
    dominant: str = "right",
    ball_trajectory: BallTrajectory | None = None,
    contact: ContactPoint | None = None,
    court_y_m: float | None = None,
) -> ClassificationResult:
    """Classify a single stroke using a rule-based decision tree.

    Uses pose features, optional ball trajectory, and optional court position
    to determine the padel stroke type.
    """
    features = _extract_features(frames, window, dominant)

    wrist_above = features["wrist_above_shoulder"]
    wrist_below = features["wrist_below_hip"]
    elbow_angle = features["elbow_angle"]
    velocity = features["wrist_velocity"]
    shoulder_rot = features["shoulder_rotation"]

    # Level 1: Height-based categorization
    if wrist_above > 0.05:
        # OVERHEAD family
        parent = "overhead"

        # Remate: full arm extension + high velocity
        if elbow_angle > 155 and velocity > 0.08:
            return ClassificationResult(
                stroke_type=StrokeType.REMATE,
                confidence=min(0.85, 0.5 + velocity * 3),
                parent_category=parent,
                features=features,
            )

        # Vibora: significant hip/shoulder rotation (sidespin)
        if abs(shoulder_rot) > 0.08 and velocity > 0.04:
            return ClassificationResult(
                stroke_type=StrokeType.VIBORA,
                confidence=0.65,
                parent_category=parent,
                features=features,
            )

        # Bandeja: controlled overhead, moderate velocity, less extension
        if elbow_angle < 150 or velocity < 0.06:
            return ClassificationResult(
                stroke_type=StrokeType.BANDEJA,
                confidence=0.60,
                parent_category=parent,
                features=features,
            )

        return ClassificationResult(
            stroke_type=StrokeType.OVERHEAD_GENERIC,
            confidence=0.45,
            parent_category=parent,
            features=features,
        )

    if wrist_below > 0.05:
        # LOW BALL family
        parent = "defense"

        # Bajada: ball dropping off glass, wrist below hip, often with forward motion
        if ball_trajectory and ball_trajectory.trajectory_type == TrajectoryType.DROP:
            return ClassificationResult(
                stroke_type=StrokeType.BAJADA,
                confidence=0.60,
                parent_category=parent,
                features=features,
            )

        # Globo: defensive lob — high arc trajectory
        if ball_trajectory and ball_trajectory.trajectory_type == TrajectoryType.LOB:
            return ClassificationResult(
                stroke_type=StrokeType.GLOBO,
                confidence=0.65,
                parent_category=parent,
                features=features,
            )

        # Default low ball: groundstroke
        if dominant == "right" and shoulder_rot > 0.03:
            return ClassificationResult(
                stroke_type=StrokeType.FOREHAND,
                confidence=0.55,
                parent_category="groundstroke",
                features=features,
            )
        elif dominant == "right":
            return ClassificationResult(
                stroke_type=StrokeType.BACKHAND,
                confidence=0.55,
                parent_category="groundstroke",
                features=features,
            )

        return ClassificationResult(
            stroke_type=StrokeType.GROUNDSTROKE_GENERIC,
            confidence=0.45,
            parent_category="groundstroke",
            features=features,
        )

    # MID-HEIGHT: volley or groundstroke
    # Volley: near the net (if court position available) or short compact swing
    if court_y_m is not None and court_y_m < 13.0:
        # Within 3m of net (net at y=10m, so y < 13m on near side)
        return ClassificationResult(
            stroke_type=StrokeType.VOLEA,
            confidence=0.70,
            parent_category="volley",
            features=features,
        )

    if velocity < 0.04 and features["arm_extension"] < 0.15:
        # Short, compact swing — likely volley
        return ClassificationResult(
            stroke_type=StrokeType.VOLEA,
            confidence=0.55,
            parent_category="volley",
            features=features,
        )

    # Groundstroke: FH vs BH by shoulder orientation
    if dominant == "right" and shoulder_rot > 0.03:
        return ClassificationResult(
            stroke_type=StrokeType.FOREHAND,
            confidence=0.55,
            parent_category="groundstroke",
            features=features,
        )
    elif dominant == "right":
        return ClassificationResult(
            stroke_type=StrokeType.BACKHAND,
            confidence=0.55,
            parent_category="groundstroke",
            features=features,
        )

    return ClassificationResult(
        stroke_type=StrokeType.UNKNOWN,
        confidence=0.30,
        parent_category="unknown",
        features=features,
    )


def classify_all_strokes(
    frames: list[tuple[float, np.ndarray]],
    windows: list[StrokeWindow],
    *,
    dominant: str = "right",
    ball_trajectories: list[BallTrajectory] | None = None,
    contacts: list[ContactPoint] | None = None,
    court_positions_y_m: list[float | None] | None = None,
) -> list[ClassificationResult]:
    """Classify all stroke windows in a clip."""
    results: list[ClassificationResult] = []
    for i, window in enumerate(windows):
        ball_traj = None
        contact = None
        court_y = None

        if contacts:
            matching = [c for c in contacts if c.stroke_window_idx == i]
            contact = matching[0] if matching else None

        if court_positions_y_m and i < len(court_positions_y_m):
            court_y = court_positions_y_m[i]

        result = classify_stroke(
            frames, window,
            dominant=dominant,
            ball_trajectory=ball_traj,
            contact=contact,
            court_y_m=court_y,
        )
        results.append(result)

    return results
