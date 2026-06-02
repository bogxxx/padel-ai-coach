from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from padel_ai_coach.cv.player.cue import PlayerCue


@dataclass
class TrackBox:
    x: int
    y: int
    w: int
    h: int
    score: float


@dataclass
class PlayerTrackFrame:
    frame_index: int
    timestamp_ms: float
    bbox: TrackBox | None
    candidate_count: int


class AppearancePlayerTracker:
    def __init__(self, cue: PlayerCue):
        self.cue = cue
        self._last_center: tuple[float, float] | None = None

    def _score_candidate(self, x: int, y: int, w: int, h: int, area: float) -> float:
        cx, cy = x + w / 2, y + h / 2
        score = min(area / 5000.0, 1.0)
        if self._last_center is not None:
            dist = np.hypot(cx - self._last_center[0], cy - self._last_center[1])
            score += max(0.0, 1.0 - dist / 400.0) * 0.5
        return float(score)

    def track_frame(self, frame_bgr: np.ndarray, frame_index: int, timestamp_ms: float) -> PlayerTrackFrame:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.cue.hsv_low), np.array(self.cue.hsv_high))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[TrackBox] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 800:
                continue
            x, y, w, h = cv2.boundingRect(contour)
            candidates.append(TrackBox(x=x, y=y, w=w, h=h, score=self._score_candidate(x, y, w, h, area)))

        if not candidates:
            return PlayerTrackFrame(frame_index, timestamp_ms, None, 0)

        best = max(candidates, key=lambda c: c.score)
        self._last_center = (best.x + best.w / 2, best.y + best.h / 2)
        return PlayerTrackFrame(frame_index, timestamp_ms, best, len(candidates))
