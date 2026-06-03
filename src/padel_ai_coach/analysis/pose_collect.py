from __future__ import annotations

from pathlib import Path

import cv2

from padel_ai_coach.cv.pose.estimator import MediaPipePoseEstimator


def collect_pose_frames(
    track_items: list[dict],
    confidence_threshold: float,
    *,
    video_index: int | None = None,
) -> tuple[list[tuple[float, object]], int]:
    """Load ROI crops and run pose estimation for tracked frames above confidence."""
    skipped_low_confidence = 0
    pose_frames: list[tuple[float, object]] = []

    estimator = MediaPipePoseEstimator()
    try:
        for item in track_items:
            if video_index is not None and int(item.get("video_index", -1)) != video_index:
                continue
            if item.get("player_id_confidence", 0.0) < confidence_threshold:
                skipped_low_confidence += 1
                continue
            roi_path = item.get("roi_path")
            if not roi_path:
                continue
            roi = cv2.imread(str(roi_path))
            if roi is None or roi.size == 0:
                continue
            pose = estimator.process(roi)
            if pose is None:
                continue
            pose_frames.append((float(item["timestamp_ms"]), pose.landmarks))
    finally:
        estimator.close()

    return pose_frames, skipped_low_confidence
