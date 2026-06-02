from __future__ import annotations

from typing import Protocol

import numpy as np

# Torso landmark indices (MediaPipe Pose). Knees are accepted so a player shown
# from the waist up or down still validates.
TORSO_LANDMARKS = (11, 12, 23, 24, 25, 26)  # L/R shoulder, L/R hip, L/R knee


class PoseValidator(Protocol):
    def is_person(self, roi_bgr: np.ndarray) -> bool: ...


class PoseCandidateValidator:
    """Confirms a candidate ROI contains a person using MediaPipe pose.

    The underlying estimator is created lazily and reused for the whole S3 run
    (a single instance) so per-frame validation stays cheap. A candidate passes
    when at least ``min_torso_landmarks`` of the six torso landmarks exceed the
    visibility threshold.
    """

    def __init__(
        self,
        estimator: object | None = None,
        min_torso_landmarks: int = 4,
        visibility_threshold: float = 0.5,
    ):
        self._estimator = estimator
        self.min_torso_landmarks = int(min_torso_landmarks)
        self.visibility_threshold = float(visibility_threshold)

    def _ensure_estimator(self) -> object:
        if self._estimator is None:
            from padel_ai_coach.cv.pose.estimator import MediaPipePoseEstimator

            self._estimator = MediaPipePoseEstimator()
        return self._estimator

    def is_person(self, roi_bgr: np.ndarray) -> bool:
        if roi_bgr is None or roi_bgr.size == 0:
            return False
        estimator = self._ensure_estimator()
        pose = estimator.process(roi_bgr)
        if pose is None:
            return False
        landmarks = pose.landmarks
        visible = sum(
            1
            for idx in TORSO_LANDMARKS
            if idx < landmarks.shape[0] and float(landmarks[idx, 3]) > self.visibility_threshold
        )
        return visible >= self.min_torso_landmarks

    def close(self) -> None:
        estimator = self._estimator
        if estimator is not None and hasattr(estimator, "close"):
            estimator.close()
