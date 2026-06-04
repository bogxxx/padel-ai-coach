"""Ball detection and tracking data models."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class TrajectoryType(str, Enum):
    LOB = "lob"           # high arc, defensive
    DRIVE = "drive"       # flat, fast
    SMASH = "smash"       # downward, aggressive
    DROP = "drop"         # short, low
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class BallDetection:
    """Single-frame ball position."""

    frame_index: int
    x: float  # pixel x
    y: float  # pixel y
    confidence: float  # detector confidence [0, 1]


@dataclass
class BallTrajectory:
    """A continuous ball trajectory segment between bounces/contacts."""

    detections: list[BallDetection] = field(default_factory=list)
    trajectory_type: TrajectoryType = TrajectoryType.UNKNOWN
    speed_px_per_frame: float = 0.0  # average speed in pixels/frame
    max_height_px: float = 0.0  # highest point (lowest y in image coords)


@dataclass
class ContactPoint:
    """Estimated ball-racket contact event."""

    frame_index: int
    timestamp_ms: float
    ball_x: float
    ball_y: float
    wrist_x: float
    wrist_y: float
    distance_px: float  # ball-wrist distance at contact
    contact_height_normalized: float  # ball y relative to frame height
    stroke_window_idx: int | None = None  # index into stroke_events if matched
