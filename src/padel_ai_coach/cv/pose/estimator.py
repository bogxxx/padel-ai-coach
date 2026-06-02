from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from padel_ai_coach.shared.paths import REPO_ROOT

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)
MODEL_CACHE = REPO_ROOT / ".cache" / "pose_landmarker_lite.task"


@dataclass(frozen=True)
class PoseFrame:
    timestamp_ms: float
    landmarks: np.ndarray
    visibility_mean: float


def _ensure_model() -> Path:
    if MODEL_CACHE.exists():
        return MODEL_CACHE
    MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_CACHE)
    return MODEL_CACHE


class MediaPipePoseEstimator:
    def __init__(self) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        model_path = str(_ensure_model())
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def process(self, frame_bgr: np.ndarray) -> PoseFrame | None:
        import mediapipe as mp

        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._landmarker.detect(mp_image)
        if not result.pose_landmarks:
            return None
        lm = result.pose_landmarks[0]
        arr = np.array([[p.x, p.y, p.z, p.visibility] for p in lm], dtype=np.float32)
        return PoseFrame(timestamp_ms=0.0, landmarks=arr, visibility_mean=float(arr[:, 3].mean()))

    def close(self) -> None:
        self._landmarker.close()
