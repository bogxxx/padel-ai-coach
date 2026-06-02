from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from padel_ai_coach.shared.paths import REPO_ROOT

# EfficientDet-Lite0 object detector (COCO classes, includes "person").
# Cached under .cache/ exactly like the pose landmarker model in estimator.py.
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/object_detector/"
    "efficientdet_lite0/float32/1/efficientdet_lite0.tflite"
)
MODEL_CACHE = REPO_ROOT / ".cache" / "efficientdet_lite0.tflite"


@dataclass(frozen=True)
class PersonDetection:
    """A single detected person in one frame."""

    bbox: tuple[int, int, int, int]  # x, y, w, h (pixels)
    score: float  # detector confidence in [0, 1]


class PersonDetector(Protocol):
    """Per-frame person localization, independent of shirt color (ARCH-005)."""

    def detect(self, frame_bgr: np.ndarray) -> list[PersonDetection]: ...


def _ensure_model() -> Path:
    if MODEL_CACHE.exists():
        return MODEL_CACHE
    MODEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, MODEL_CACHE)
    return MODEL_CACHE


class MediaPipePersonDetector:
    """Default CPU person detector (GEN-001 stack).

    Wraps the MediaPipe Tasks ObjectDetector with EfficientDet-Lite0, keeping
    only the "person" category. The underlying detector is created lazily and
    reused across the whole S3 run; call :meth:`close` when finished. No model
    download happens until the first :meth:`detect` call, so unit tests that
    inject a fake detector never touch the network.
    """

    def __init__(self, score_threshold: float = 0.4, max_results: int = 16):
        self.score_threshold = float(score_threshold)
        self.max_results = int(max_results)
        self._detector: object | None = None

    def _ensure_detector(self) -> object:
        if self._detector is None:
            import mediapipe as mp
            from mediapipe.tasks.python import vision

            model_path = str(_ensure_model())
            options = vision.ObjectDetectorOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
                running_mode=vision.RunningMode.IMAGE,
                score_threshold=self.score_threshold,
                max_results=self.max_results,
                category_allowlist=["person"],
            )
            self._detector = vision.ObjectDetector.create_from_options(options)
        return self._detector

    def detect(self, frame_bgr: np.ndarray) -> list[PersonDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []
        import mediapipe as mp

        detector = self._ensure_detector()
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = detector.detect(mp_image)

        detections: list[PersonDetection] = []
        for det in result.detections:
            categories = det.categories or []
            if not any(c.category_name == "person" for c in categories):
                continue
            score = max((c.score for c in categories if c.category_name == "person"), default=0.0)
            box = det.bounding_box
            detections.append(
                PersonDetection(
                    bbox=(
                        int(box.origin_x),
                        int(box.origin_y),
                        int(box.width),
                        int(box.height),
                    ),
                    score=float(score),
                )
            )
        return detections

    def close(self) -> None:
        detector = self._detector
        if detector is not None and hasattr(detector, "close"):
            detector.close()
        self._detector = None
