"""Tests for court calibration and homography."""
from __future__ import annotations

import numpy as np

from padel_ai_coach.cv.court.calibration import (
    _cluster_lines,
    _line_angle,
    _line_intersection,
    calibrate_court,
    compute_court_metrics,
)
from padel_ai_coach.cv.court.models import (
    COURT_LENGTH_M,
    COURT_WIDTH_M,
    CourtCalibration,
    NET_Y_M,
)


def test_line_angle_horizontal():
    assert abs(_line_angle(0, 0, 100, 0) - 0.0) < 1.0


def test_line_angle_vertical():
    assert abs(_line_angle(0, 0, 0, 100) - 90.0) < 1.0


def test_line_angle_diagonal():
    angle = _line_angle(0, 0, 100, 100)
    assert 40 < angle < 50


def test_cluster_lines_separates_h_and_v():
    lines = np.array([
        [0, 0, 100, 0],    # horizontal
        [0, 50, 100, 50],  # horizontal
        [50, 0, 50, 100],  # vertical
        [80, 0, 80, 100],  # vertical
        [0, 0, 100, 100],  # diagonal — should be excluded
    ])
    h, v = _cluster_lines(lines)
    assert len(h) == 2
    assert len(v) == 2


def test_line_intersection():
    # Horizontal line y=50 and vertical line x=80
    pt = _line_intersection(
        np.array([0, 50, 100, 50]),
        np.array([80, 0, 80, 100]),
    )
    assert pt is not None
    assert abs(pt[0] - 80) < 0.1
    assert abs(pt[1] - 50) < 0.1


def test_line_intersection_parallel_returns_none():
    pt = _line_intersection(
        np.array([0, 0, 100, 0]),
        np.array([0, 50, 100, 50]),
    )
    assert pt is None


def test_calibrate_court_with_known_corners():
    """Given exact pixel corners, homography should map to court meters accurately."""
    # Simulate a perspective view of the court
    corners_px = np.array([
        [100, 500],   # near-left
        [700, 500],   # near-right
        [600, 200],   # far-right
        [200, 200],   # far-left
    ], dtype=np.float64)

    # Create a dummy frame (just needs shape)
    frame = np.zeros((600, 800, 3), dtype=np.uint8)

    cal = calibrate_court(frame, frame_index=0, corners_px=corners_px)
    assert cal is not None
    assert cal.confidence in ("high", "medium", "low")
    assert cal.reprojection_error >= 0

    # The corners should map close to the court reference points
    mapped = cal.pixel_to_meters(corners_px)
    assert mapped.shape == (4, 2)

    # Near-left should be near (0, 0)
    assert abs(mapped[0, 0]) < 1.0
    assert abs(mapped[0, 1]) < 1.0

    # Near-right should be near (10, 0)
    assert abs(mapped[1, 0] - COURT_WIDTH_M) < 1.0
    assert abs(mapped[1, 1]) < 1.0

    # Far-right should be near (10, 20)
    assert abs(mapped[2, 0] - COURT_WIDTH_M) < 1.0
    assert abs(mapped[2, 1] - COURT_LENGTH_M) < 1.0


def test_calibrate_court_roundtrip():
    """pixel → meters → pixel should be identity (within tolerance)."""
    corners_px = np.array([
        [100, 500], [700, 500], [600, 200], [200, 200],
    ], dtype=np.float64)
    frame = np.zeros((600, 800, 3), dtype=np.uint8)

    cal = calibrate_court(frame, corners_px=corners_px)
    assert cal is not None

    test_pts = np.array([[400, 350], [300, 400]], dtype=np.float64)
    meters = cal.pixel_to_meters(test_pts)
    back = cal.meters_to_pixel(meters)
    np.testing.assert_allclose(back, test_pts, atol=1.0)


def test_compute_court_metrics_basic():
    """Court metrics from known positions."""
    corners_px = np.array([
        [100, 500], [700, 500], [600, 200], [200, 200],
    ], dtype=np.float64)
    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    cal = calibrate_court(frame, corners_px=corners_px)
    assert cal is not None

    # Simulate hip positions at various court locations
    hip_positions = [
        (0, 0.0, 400.0, 450.0),   # near center
        (1, 200.0, 400.0, 350.0), # mid court
        (2, 400.0, 400.0, 250.0), # far side
    ]

    metrics = compute_court_metrics(cal, hip_positions)
    assert len(metrics.positions) == 3
    assert metrics.depth_range_m > 0
    assert metrics.lateral_range_m >= 0
    assert metrics.confidence == cal.confidence


def test_compute_court_metrics_empty():
    metrics = compute_court_metrics(
        CourtCalibration(
            H=np.eye(3), H_inv=np.eye(3),
            corners_px=np.zeros((4, 2)),
            reprojection_error=0, confidence="low",
        ),
        [],
    )
    assert metrics.confidence == "insufficient_footage"
    assert len(metrics.positions) == 0
