"""Ball trajectory tracking and contact point estimation.

Smooths raw ball detections with a simple Kalman-like filter, segments
trajectories between bounces, classifies trajectory type, and estimates
ball-racket contact points by correlating ball position with player wrist
position during stroke windows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from padel_ai_coach.cv.ball.models import (
    BallDetection,
    BallTrajectory,
    ContactPoint,
    TrajectoryType,
)
from padel_ai_coach.cv.metrics.segmentation import StrokeWindow

# MediaPipe landmark indices
R_WRIST, L_WRIST = 16, 15


def smooth_detections(
    detections: list[BallDetection | None],
    max_gap: int = 3,
) -> list[BallDetection | None]:
    """Fill short gaps in ball detections via linear interpolation."""
    result = list(detections)
    n = len(result)

    for i in range(n):
        if result[i] is not None:
            continue
        # Find previous and next valid detections
        prev_idx = None
        for j in range(i - 1, -1, -1):
            if result[j] is not None:
                prev_idx = j
                break
        next_idx = None
        for j in range(i + 1, n):
            if result[j] is not None:
                next_idx = j
                break

        if prev_idx is not None and next_idx is not None:
            gap = next_idx - prev_idx
            if gap <= max_gap + 1:
                prev_det = result[prev_idx]
                next_det = result[next_idx]
                assert prev_det is not None and next_det is not None
                t = (i - prev_idx) / gap
                x = prev_det.x + t * (next_det.x - prev_det.x)
                y = prev_det.y + t * (next_det.y - prev_det.y)
                conf = min(prev_det.confidence, next_det.confidence) * 0.5
                result[i] = BallDetection(
                    frame_index=i, x=x, y=y, confidence=conf,
                )

    return result


def segment_trajectories(
    detections: list[BallDetection | None],
    direction_change_threshold: float = 0.3,
) -> list[BallTrajectory]:
    """Segment ball detections into trajectory arcs between direction changes."""
    valid = [(i, d) for i, d in enumerate(detections) if d is not None]
    if len(valid) < 3:
        if valid:
            return [BallTrajectory(detections=[d for _, d in valid])]
        return []

    trajectories: list[BallTrajectory] = []
    current: list[BallDetection] = [valid[0][1]]

    # Track the last non-zero dy direction for bounce detection.
    last_dy: float = 0.0

    for k in range(1, len(valid)):
        _, det = valid[k]
        _, prev = valid[k - 1]
        dy_curr = det.y - prev.y

        # Update direction tracking, ignoring near-zero movements.
        if abs(dy_curr) > direction_change_threshold:
            if last_dy != 0.0 and dy_curr * last_dy < 0:
                # Direction reversal — bounce detected, start new trajectory.
                if len(current) >= 2:
                    trajectories.append(BallTrajectory(detections=list(current)))
                current = [prev]
            last_dy = dy_curr
        # If dy_curr is near zero, keep last_dy unchanged (coasting at apex).

        current.append(det)

    if len(current) >= 2:
        trajectories.append(BallTrajectory(detections=list(current)))

    # Classify each trajectory
    for traj in trajectories:
        _classify_trajectory(traj)

    return trajectories


def _classify_trajectory(traj: BallTrajectory) -> None:
    """Classify trajectory type and compute speed."""
    if len(traj.detections) < 2:
        traj.trajectory_type = TrajectoryType.UNKNOWN
        return

    ys = [d.y for d in traj.detections]
    xs = [d.x for d in traj.detections]

    # Speed: average displacement per frame
    displacements = []
    for i in range(1, len(traj.detections)):
        dx = traj.detections[i].x - traj.detections[i - 1].x
        dy = traj.detections[i].y - traj.detections[i - 1].y
        displacements.append(np.hypot(dx, dy))
    traj.speed_px_per_frame = float(np.mean(displacements)) if displacements else 0.0

    # Max height (min y in image coords)
    traj.max_height_px = float(min(ys))

    # Classify by arc shape
    y_range = max(ys) - min(ys)
    x_range = max(xs) - min(xs)

    # Net direction: is ball going up (toward far baseline) or down?
    y_delta = ys[-1] - ys[0]  # positive = ball moving down in image

    if y_range > 100 and y_delta < -50:
        # Large upward arc — lob
        traj.trajectory_type = TrajectoryType.LOB
    elif y_delta > 50 and traj.speed_px_per_frame > 15:
        # Fast downward — smash
        traj.trajectory_type = TrajectoryType.SMASH
    elif y_range < 30 and x_range > 50:
        # Flat, mostly horizontal — drive
        traj.trajectory_type = TrajectoryType.DRIVE
    elif y_range < 50 and x_range < 50:
        # Short, low — drop
        traj.trajectory_type = TrajectoryType.DROP
    else:
        traj.trajectory_type = TrajectoryType.DRIVE  # default


def estimate_contacts(
    detections: list[BallDetection | None],
    frames_with_poses: list[tuple[float, np.ndarray]],
    stroke_windows: list[StrokeWindow],
    *,
    dominant: str = "right",
    max_distance_px: float = 80.0,
    frame_height: int = 720,
) -> list[ContactPoint]:
    """Estimate ball-racket contact points during stroke windows.

    For each stroke window, finds the frame where the ball is closest to
    the player's wrist — that's the estimated contact frame.
    """
    wrist_idx = R_WRIST if dominant == "right" else L_WRIST
    contacts: list[ContactPoint] = []

    for sw_idx, window in enumerate(stroke_windows):
        best_dist = float("inf")
        best_contact: ContactPoint | None = None

        for frame_i in range(window.start_idx, min(window.end_idx + 1, len(frames_with_poses))):
            if frame_i >= len(detections) or detections[frame_i] is None:
                continue
            if frame_i >= len(frames_with_poses):
                continue

            ball = detections[frame_i]
            assert ball is not None
            ts, lm = frames_with_poses[frame_i]

            if lm[wrist_idx, 3] < 0.5:
                continue

            # Wrist position in pixels (landmarks are normalized 0-1)
            wrist_x = lm[wrist_idx, 0] * frame_height * 16 / 9  # approximate
            wrist_y = lm[wrist_idx, 1] * frame_height

            dist = np.hypot(ball.x - wrist_x, ball.y - wrist_y)
            if dist < best_dist and dist < max_distance_px:
                best_dist = dist
                best_contact = ContactPoint(
                    frame_index=frame_i,
                    timestamp_ms=ts,
                    ball_x=ball.x,
                    ball_y=ball.y,
                    wrist_x=wrist_x,
                    wrist_y=wrist_y,
                    distance_px=float(dist),
                    contact_height_normalized=ball.y / frame_height,
                    stroke_window_idx=sw_idx,
                )

        if best_contact is not None:
            contacts.append(best_contact)

    return contacts
