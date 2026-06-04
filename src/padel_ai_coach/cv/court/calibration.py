"""Court line detection and homography calibration.

Detects padel court lines via Canny + Hough transform, clusters them into
horizontal/vertical groups, finds intersection points, and computes a
homography mapping pixel coordinates to real-world court meters.

Uses only OpenCV (GEN-001 stack) — no additional dependencies.
"""
from __future__ import annotations

import logging

import cv2
import numpy as np

from padel_ai_coach.cv.court.models import (
    COURT_CORNERS_M,
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    CourtCalibration,
    CourtMetrics,
    NET_Y_M,
    PlayerCourtPosition,
)

logger = logging.getLogger(__name__)


def _detect_lines(
    frame_bgr: np.ndarray,
    *,
    canny_low: int = 50,
    canny_high: int = 150,
    hough_threshold: int = 80,
    min_line_length: int = 100,
    max_line_gap: int = 30,
) -> np.ndarray | None:
    """Detect line segments via Canny + probabilistic Hough transform.

    Returns Nx4 array of (x1, y1, x2, y2) or None if no lines found.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, canny_low, canny_high)

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=hough_threshold,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap,
    )
    if lines is None:
        return None
    return lines.reshape(-1, 4)


def _line_angle(x1: float, y1: float, x2: float, y2: float) -> float:
    """Angle of line segment in degrees [0, 180)."""
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
    return float(angle)


def _cluster_lines(
    lines: np.ndarray,
    angle_tolerance: float = 15.0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Split lines into roughly horizontal (0°/180°) and vertical (90°) groups."""
    horizontal: list[np.ndarray] = []
    vertical: list[np.ndarray] = []

    for line in lines:
        x1, y1, x2, y2 = line
        angle = _line_angle(x1, y1, x2, y2)
        if angle < angle_tolerance or angle > (180 - angle_tolerance):
            horizontal.append(line)
        elif abs(angle - 90) < angle_tolerance:
            vertical.append(line)

    return horizontal, vertical


def _line_intersection(
    l1: np.ndarray, l2: np.ndarray,
) -> tuple[float, float] | None:
    """Intersection point of two line segments (extended to infinite lines)."""
    x1, y1, x2, y2 = l1.astype(np.float64)
    x3, y3, x4, y4 = l2.astype(np.float64)

    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None

    t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
    px = x1 + t * (x2 - x1)
    py = y1 + t * (y2 - y1)
    return (float(px), float(py))


def _find_court_corners(
    horizontal: list[np.ndarray],
    vertical: list[np.ndarray],
    frame_w: int,
    frame_h: int,
) -> np.ndarray | None:
    """Find 4 court corners from line intersections.

    Returns 4x2 array ordered: near-left, near-right, far-right, far-left,
    or None if insufficient intersections.
    """
    if len(horizontal) < 2 or len(vertical) < 2:
        return None

    # Find all intersection points within frame bounds
    points: list[tuple[float, float]] = []
    margin = 0.1  # allow 10% outside frame
    x_min, x_max = -frame_w * margin, frame_w * (1 + margin)
    y_min, y_max = -frame_h * margin, frame_h * (1 + margin)

    for h_line in horizontal:
        for v_line in vertical:
            pt = _line_intersection(np.array(h_line), np.array(v_line))
            if pt is not None and x_min <= pt[0] <= x_max and y_min <= pt[1] <= y_max:
                points.append(pt)

    if len(points) < 4:
        return None

    # Cluster nearby points (within 20px) and take centroids
    pts = np.array(points, dtype=np.float64)
    clustered: list[np.ndarray] = []
    used = np.zeros(len(pts), dtype=bool)
    for i in range(len(pts)):
        if used[i]:
            continue
        cluster = [pts[i]]
        used[i] = True
        for j in range(i + 1, len(pts)):
            if not used[j] and np.linalg.norm(pts[i] - pts[j]) < 20:
                cluster.append(pts[j])
                used[j] = True
        clustered.append(np.mean(cluster, axis=0))

    if len(clustered) < 4:
        return None

    # Order corners: sort by angle from centroid
    corners = np.array(clustered[:max(len(clustered), 4)], dtype=np.float64)
    centroid = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - centroid[1], corners[:, 0] - centroid[0])
    order = np.argsort(angles)
    corners = corners[order]

    # Take the 4 most extreme corners (convex hull)
    if len(corners) > 4:
        hull = cv2.convexHull(corners.reshape(-1, 1, 2).astype(np.float32))
        hull_pts = hull.reshape(-1, 2).astype(np.float64)
        if len(hull_pts) >= 4:
            # Take 4 corners with largest angles (most "corner-like")
            corners = hull_pts[:4]
        else:
            corners = corners[:4]

    # Reorder: near-left (bottom-left), near-right (bottom-right),
    # far-right (top-right), far-left (top-left)
    # "Near" = larger y (bottom of image), "Far" = smaller y (top)
    sorted_by_y = corners[np.argsort(corners[:, 1])]
    top_two = sorted_by_y[:2]  # far
    bottom_two = sorted_by_y[2:]  # near

    top_sorted = top_two[np.argsort(top_two[:, 0])]
    bottom_sorted = bottom_two[np.argsort(bottom_two[:, 0])]

    ordered = np.array([
        bottom_sorted[0],  # near-left
        bottom_sorted[1],  # near-right
        top_sorted[1],     # far-right
        top_sorted[0],     # far-left
    ], dtype=np.float64)

    return ordered


def calibrate_court(
    frame_bgr: np.ndarray,
    frame_index: int = 0,
    *,
    corners_px: np.ndarray | None = None,
) -> CourtCalibration | None:
    """Calibrate court from a single frame.

    If ``corners_px`` is provided (4x2 array), uses those directly.
    Otherwise attempts automatic line detection.

    Returns None if calibration fails.
    """
    h, w = frame_bgr.shape[:2]

    if corners_px is None:
        lines = _detect_lines(frame_bgr)
        if lines is None:
            logger.info("No lines detected in frame %d", frame_index)
            return None

        horizontal, vertical = _cluster_lines(lines)
        corners_px = _find_court_corners(horizontal, vertical, w, h)
        if corners_px is None:
            logger.info("Could not find 4 court corners in frame %d", frame_index)
            return None

    corners_px = np.asarray(corners_px, dtype=np.float64).reshape(4, 2)
    court_pts = COURT_CORNERS_M.astype(np.float64)

    H, mask = cv2.findHomography(corners_px, court_pts)
    if H is None:
        logger.info("Homography computation failed for frame %d", frame_index)
        return None

    H_inv, _ = cv2.findHomography(court_pts, corners_px)
    if H_inv is None:
        return None

    # Compute reprojection error
    projected = cv2.perspectiveTransform(
        corners_px.reshape(-1, 1, 2), H
    ).reshape(-1, 2)
    errors = np.linalg.norm(projected - court_pts, axis=1)
    mean_error = float(np.mean(errors))

    if mean_error < 0.5:
        confidence = "high"
    elif mean_error < 2.0:
        confidence = "medium"
    else:
        confidence = "low"

    return CourtCalibration(
        H=H,
        H_inv=H_inv,
        corners_px=corners_px,
        reprojection_error=mean_error,
        confidence=confidence,
        calibration_frame_index=frame_index,
    )


def compute_court_metrics(
    calibration: CourtCalibration,
    hip_positions_px: list[tuple[int, float, float, float]],
) -> CourtMetrics:
    """Compute positioning metrics from calibrated hip positions.

    Args:
        calibration: Court calibration result.
        hip_positions_px: List of (frame_index, timestamp_ms, hip_x_px, hip_y_px).

    Returns:
        CourtMetrics with real-world positioning data.
    """
    if not hip_positions_px:
        return CourtMetrics(confidence="insufficient_footage")

    positions: list[PlayerCourtPosition] = []
    for frame_idx, ts, hx, hy in hip_positions_px:
        court_pos = calibration.pixel_to_meters(np.array([[hx, hy]]))
        x_m = float(court_pos[0, 0])
        y_m = float(court_pos[0, 1])
        dist_net = abs(y_m - NET_Y_M)
        positions.append(PlayerCourtPosition(
            frame_index=frame_idx,
            timestamp_ms=ts,
            x_m=x_m,
            y_m=y_m,
            distance_to_net_m=dist_net,
        ))

    y_vals = [p.y_m for p in positions]
    x_vals = [p.x_m for p in positions]
    net_dists = [p.distance_to_net_m for p in positions]

    mean_depth = float(np.mean(y_vals))
    depth_range = float(max(y_vals) - min(y_vals))
    mean_net_dist = float(np.mean(net_dists))
    net_zone_count = sum(1 for d in net_dists if d < 3.0)
    net_zone_pct = net_zone_count / len(positions) * 100.0
    lateral_range = float(max(x_vals) - min(x_vals))

    return CourtMetrics(
        positions=positions,
        mean_depth_m=round(mean_depth, 2),
        depth_range_m=round(depth_range, 2),
        mean_net_distance_m=round(mean_net_dist, 2),
        time_in_net_zone_pct=round(net_zone_pct, 1),
        lateral_range_m=round(lateral_range, 2),
        confidence=calibration.confidence,
    )
