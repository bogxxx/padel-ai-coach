"""Court calibration data models."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# Official padel court dimensions in meters (ITF/FIP standard).
COURT_LENGTH_M = 20.0  # baseline to baseline
COURT_WIDTH_M = 10.0   # sideline to sideline
NET_Y_M = 10.0         # net is at the midpoint
SERVICE_LINE_OFFSET_M = 3.0  # service line is 3m from the net on each side


# Reference court corners in meters (bird's-eye, origin at near-left corner).
# Order: near-left, near-right, far-right, far-left.
COURT_CORNERS_M = np.array([
    [0.0, 0.0],
    [COURT_WIDTH_M, 0.0],
    [COURT_WIDTH_M, COURT_LENGTH_M],
    [0.0, COURT_LENGTH_M],
], dtype=np.float64)


@dataclass
class CourtCalibration:
    """Homography-based court calibration result."""

    # 3x3 homography matrix: pixel → court meters.
    H: np.ndarray
    # 3x3 inverse: court meters → pixel.
    H_inv: np.ndarray
    # Detected court corners in pixel coordinates (4x2, same order as COURT_CORNERS_M).
    corners_px: np.ndarray
    # Mean reprojection error in pixels.
    reprojection_error: float
    # Confidence: "high" if error < 5px, "medium" < 15px, "low" otherwise.
    confidence: str
    # Frame index used for calibration.
    calibration_frame_index: int = 0

    def pixel_to_meters(self, px: np.ndarray) -> np.ndarray:
        """Convert Nx2 pixel coordinates to court meters."""
        pts = np.asarray(px, dtype=np.float64).reshape(-1, 1, 2)
        import cv2
        out = cv2.perspectiveTransform(pts, self.H)
        return out.reshape(-1, 2)

    def meters_to_pixel(self, meters: np.ndarray) -> np.ndarray:
        """Convert Nx2 court-meter coordinates to pixels."""
        pts = np.asarray(meters, dtype=np.float64).reshape(-1, 1, 2)
        import cv2
        out = cv2.perspectiveTransform(pts, self.H_inv)
        return out.reshape(-1, 2)


@dataclass
class PlayerCourtPosition:
    """Player position in court coordinates for a single frame."""

    frame_index: int
    timestamp_ms: float
    x_m: float  # lateral position (0 = left sideline, 10 = right)
    y_m: float  # depth (0 = near baseline, 20 = far baseline)
    distance_to_net_m: float  # absolute distance to net line


@dataclass
class CourtMetrics:
    """Aggregated court-calibrated positioning metrics."""

    positions: list[PlayerCourtPosition] = field(default_factory=list)
    mean_depth_m: float = 0.0
    depth_range_m: float = 0.0
    mean_net_distance_m: float = 0.0
    time_in_net_zone_pct: float = 0.0  # % of time within 3m of net
    lateral_range_m: float = 0.0
    confidence: str = "low"
