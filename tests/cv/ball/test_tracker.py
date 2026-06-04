"""Tests for ball tracking and contact estimation (no torch required)."""
from __future__ import annotations

import numpy as np

from padel_ai_coach.cv.ball.detector import NullBallDetector
from padel_ai_coach.cv.ball.models import BallDetection, TrajectoryType
from padel_ai_coach.cv.ball.tracker import (
    estimate_contacts,
    segment_trajectories,
    smooth_detections,
)
from padel_ai_coach.cv.metrics.segmentation import StrokeWindow


def test_null_detector_returns_none():
    det = NullBallDetector()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    results = det.detect([frame, frame, frame])
    assert all(r is None for r in results)


def test_smooth_detections_fills_short_gap():
    dets: list[BallDetection | None] = [
        BallDetection(0, 100.0, 200.0, 0.9),
        None,
        BallDetection(2, 120.0, 210.0, 0.9),
    ]
    smoothed = smooth_detections(dets, max_gap=3)
    assert smoothed[1] is not None
    assert abs(smoothed[1].x - 110.0) < 1.0
    assert abs(smoothed[1].y - 205.0) < 1.0


def test_smooth_detections_skips_long_gap():
    dets: list[BallDetection | None] = [
        BallDetection(0, 100.0, 200.0, 0.9),
        None, None, None, None, None,
        BallDetection(6, 200.0, 300.0, 0.9),
    ]
    smoothed = smooth_detections(dets, max_gap=3)
    # Gap of 5 frames — should NOT be filled
    assert smoothed[3] is None


def test_segment_trajectories_single_arc():
    dets: list[BallDetection | None] = [
        BallDetection(i, 100.0 + i * 10, 300.0 - i * 5, 0.9)
        for i in range(10)
    ]
    trajs = segment_trajectories(dets)
    assert len(trajs) >= 1
    assert trajs[0].trajectory_type != TrajectoryType.UNKNOWN


def test_segment_trajectories_bounce_splits():
    """A direction reversal in y should split into two trajectories."""
    dets: list[BallDetection | None] = []
    # Ball going down (y increasing) — 6 frames for enough history
    for i in range(6):
        dets.append(BallDetection(i, 100.0, 200.0 + i * 20, 0.9))
    # Ball going up (y decreasing) — clear bounce reversal
    for i in range(6, 12):
        dets.append(BallDetection(i, 100.0, 300.0 - (i - 6) * 20, 0.9))
    trajs = segment_trajectories(dets, direction_change_threshold=5.0)
    assert len(trajs) >= 2


def test_segment_trajectories_empty():
    trajs = segment_trajectories([None, None, None])
    assert trajs == []


def test_estimate_contacts_finds_closest_ball_to_wrist():
    """Contact should be at the frame where ball is closest to wrist."""
    R_WRIST = 16
    # Create ball detections moving across the frame
    dets: list[BallDetection | None] = [
        BallDetection(i, 300.0 + i * 10, 200.0, 0.9)
        for i in range(20)
    ]

    # Create pose frames with wrist at a fixed position
    frames_with_poses = []
    for i in range(20):
        lm = np.full((33, 4), 0.5, dtype=np.float64)
        lm[:, 3] = 0.9
        # Wrist at normalized (0.5, 0.4) → pixel ~(640, 288) for 720p
        lm[R_WRIST, 0] = 0.5
        lm[R_WRIST, 1] = 0.4
        frames_with_poses.append((float(i * 200), lm))

    # One stroke window covering frames 5-15
    windows = [StrokeWindow(
        start_idx=5, peak_idx=10, end_idx=15,
        start_ms=1000, peak_ms=2000, end_ms=3000,
        type_hint="volley", wrist_velocity=0.1, hip_drop=0.01,
    )]

    contacts = estimate_contacts(
        dets, frames_with_poses, windows,
        dominant="right", max_distance_px=500, frame_height=720,
    )
    # Should find at least one contact
    assert len(contacts) >= 1
    assert contacts[0].stroke_window_idx == 0
    assert contacts[0].distance_px > 0
